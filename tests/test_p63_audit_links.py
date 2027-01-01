"""Synthetic P6.3 declarations only. No register, result body, actual run or producer."""

from hashlib import sha256
import json

import pytest

from scripts import check_p63_audit_links as links
from src.app.historical_p63_audit import audit_summary

# Invented values shaped like the public producer contracts. These are not measurements.
PILOT, REPLAY, SLEEP, SLEEP_DEV, SCHEDULE, _, COMBINED, _, PARENT, PARENT_DEV = links.FAMILIES
PRIVATE = "PRIVATE_SENTINEL"
CAP = 256 * 1024**2
LABELS = {member: name for name, member in links.MEMBERS.items()}
GEOMETRY = {
    "gating": (3, 216),
    "replay": (8, 684),
    "sleep": (9, 648),
    "schedule": (11, 792),
    "combined": (17, 1224),
    "parent": (8, 576),
}


def _encode(row):
    return json.dumps(row, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()


def _pair(family, plan, *, attempt="original"):
    kind = family.split("-")[1]
    pilot, development = family.endswith("-pilot"), family.endswith("-development")
    arms, wake = GEOMETRY[kind]
    stem = family.removesuffix("-pilot").replace("-", "_")
    train = f"continual_{kind}_factor_train_only_v1"
    if pilot:
        train = f"continual_mechanism_{kind}_dev_v1"
    manifest: dict = dict(protocol_id=train, seeds=[1, 2, 3], arms=list(range(arms)))
    protocol = f"continual_{kind}_factor_outer_development_v1" if development else train
    if not pilot:
        manifest["max_process_rss_bytes"] = CAP
    req: dict = dict(schema_id=f"{stem}_request_v1", manifest=manifest, wall_limit_seconds=120)
    req.update(source_sha256={PRIVATE: "a" * 64}, adapter_sha256="b" * 64)
    req.update(manifest_sha256=sha256(_encode(manifest)).hexdigest(), started_utc=attempt)
    req.update(command=[f"{PRIVATE}/{attempt}", "-m", "synthetic", "--worker"])
    req.update(python_version="3.11.0", numpy_version="2.1.0")
    audit: dict = dict(
        schema_id=f"{stem}_audit_v1",
        status="completed",
        protocol_id=protocol,
        seed_count=3,
        cell_count=3 * arms,
        elapsed_seconds=0.25 if attempt == "original" else 0.75,
    )
    if not pilot:
        req["max_process_rss_bytes"] = CAP
        audit["process_rss"] = dict(
            pid=23456789, start_bytes=32, peak_bytes=64, sample_count=2, interval_seconds=0.005
        )
    if kind in ("gating", "replay", "sleep"):
        charge = "planned_wake_updates" if kind == "gating" else "planned_optimizer_updates"
        req[charge] = audit[charge] = wake
        if family == SLEEP:
            audit["guarded_sleep_attempts"] = 15
    else:
        guards = {"schedule": 0, "combined": 144, "parent": 54}[kind]
        maximum = {"schedule": 1014, "combined": 1548, "parent": 576}[kind]
        req.update(planned_wake_optimizer_updates=wake, maximum_executed_optimizer_updates=maximum)
        audit["decision_count"] = 648 if kind == "combined" else 216
        work = dict(executed_optimizer_updates=wake, guarded_attempts=guards, rolled_back_events=0)
        work.update(applied_replay_updates=0, rejected_executed_replay_updates=0)
        if guards:
            req.update(planned_guarded_attempts=guards, planned_guard_evaluations=2 * guards)
            work.update(
                wake_optimizer_updates=wake,
                guard_evaluations=2 * guards,
                guard_examples=36 * guards,
                accepted_own_sleep_events=guards,
                proposed_splits=45 if kind == "parent" else 0,
                applied_splits=0,
            )
            if kind == "parent":
                suffix = "_before_copies" if development else ""
                req["persistent_labeled_array_bytes_per_seed" + suffix] = 960
                work["zero_add_guarded_attempts"] = 9
            else:
                work.update(proposed_removed_prunes=0, applied_removed_prunes=0)
        else:
            work["accepted_sleep_events"] = 0
        audit["work"] = work
    if development:
        base = family.replace("-development", "-preflight")
        refs = {k: plan[LABELS[base, "original", k]][1] for k in ("request", "result", "audit")}
        req.update(
            protocol_id=protocol,
            metric_contract_id="phase6_two_task_accuracy_v1",
            planned_outer_evaluations=arms * 9,
            planned_outer_examples=arms * 180,
            reference_sha256=refs["result"],
        )
        audit.update(outer_evaluations=arms * 9, outer_examples=arms * 180)
        if kind == "parent":
            req["reference_file_sha256"], audit["reference_file_sha256"] = refs.copy(), refs
        else:
            audit["reference_sha256"] = refs["result"]
        if kind in ("combined", "parent"):
            req["paired_contrasts"], audit["contrast_count"] = [["left", "right"]], 3
    return req, audit


def _invented(monkeypatch, root, fault):
    # Use an invented size allowance, retaining the actual digest and linkage guards.
    plan = {name: (1, sha256(row[0].encode()).hexdigest()) for name, row in links.MEMBERS.items()}
    bodies: dict[str, bytes] = {}
    reads: list[str] = []

    def pin(path, body):
        assert 0 < len(body) < 2048
        bodies[path] = body
        plan[path] = (len(body), sha256(body).hexdigest())

    for family in links.FAMILIES:
        for attempt in ("original", "repeat"):
            req, audit = _pair(family, plan, attempt=attempt)
            request = LABELS[family, attempt, "request"]
            if family == PILOT and attempt == "repeat" and fault == "drift":
                req["adapter_sha256"] = "d" * 64
            pin(request, _encode(req))
            audit["request_sha256"] = plan[request][1]
            audit["result_sha256"] = plan[LABELS[family, attempt, "result"]][1]
            if family == PILOT and attempt == "repeat":
                if fault == "request":
                    audit["request_sha256"] = plan[LABELS[family, "original", "request"]][1]
                if fault == "result":
                    audit["result_sha256"] = audit["request_sha256"]
                if fault == "missing":
                    del audit["request_sha256"]
            pin(LABELS[family, attempt, "audit"], _encode(audit))

    selected = [name for name in plan if name in bodies]
    assert len(selected) == 40 and sum(map(len, bodies.values())) <= 48 * 1024
    if fault == "late":
        bodies[selected[-1]] = b"!" * len(bodies[selected[-1]])

    def read(path, sizes, consume):
        name = "artifacts/runs/" + path.relative_to(root).as_posix()
        assert name in bodies and name not in reads and sizes == (len(bodies[name]),)
        reads.append(name)
        consume(bodies[name])

    def decode(body):
        assert reads == selected
        return strict(body)

    strict = links._decode
    monkeypatch.setattr(links, "_read_once", read)
    monkeypatch.setattr(links, "load_register", lambda: plan)
    monkeypatch.setattr(links, "_check_plan", lambda records: None)
    monkeypatch.setattr(links, "MAX_BYTES", sum(map(len, bodies.values())))
    monkeypatch.setattr(links, "_decode", decode)
    return plan, reads


def test_should_reconcile_all_shapes_without_result_reads_or_private_fields(
    tmp_path, monkeypatch, capsys
):
    plan, reads = _invented(monkeypatch, tmp_path, None)
    assert links.main(["--runs-dir", str(tmp_path)]) == 0
    output = capsys.readouterr()
    assert not output.err and PRIVATE not in output.out and "23456789" not in output.out
    assert "command" not in output.out and "pid" not in output.out
    report = json.loads(output.out)
    rows = report["families"]
    assert set(rows) == set(links.FAMILIES) and report["file_count"] == len(reads) == 40
    for family, attempts in rows.items():
        assert attempts["original"]["elapsed_seconds"] == 0.25
        assert attempts["repeat"]["elapsed_seconds"] == 0.75
        for attempt, summary in attempts.items():
            for role in ("request", "audit", "result"):
                assert summary[role + "_sha256"] == plan[LABELS[family, attempt, role]][1]
    assert "process_rss" not in rows[PILOT]["repeat"]
    assert rows[REPLAY]["original"]["planned_optimizer_updates"] == 684
    assert rows[SLEEP]["original"]["guarded_sleep_attempts"] == 15
    assert rows[SCHEDULE]["repeat"]["work"]["accepted_sleep_events"] == 0
    assert rows[COMBINED]["original"]["work"]["guarded_attempts"] == 144
    assert rows[PARENT_DEV]["repeat"]["process_rss"]["peak_bytes"] == 64
    refs = rows[PARENT_DEV]["repeat"]["reference_file_sha256"]
    assert refs["audit"] == plan[LABELS[PARENT, "original", "audit"]][1]


@pytest.mark.parametrize("fault", ["late", "request", "result", "drift", "missing"])
def test_should_refuse_a_wrong_attempt_role_or_pin_without_a_partial_public_receipt(
    tmp_path, monkeypatch, capsys, fault
):
    _, reads = _invented(monkeypatch, tmp_path, fault)
    if fault == "late":
        monkeypatch.setattr(links, "_decode", lambda _: pytest.fail("decode before admission"))
    assert links.main(["--runs-dir", str(tmp_path)]) == 1
    output = capsys.readouterr()
    assert not output.out and len(reads) == 40 and "p63-" in output.err
    assert PRIVATE not in output.err and str(tmp_path) not in output.err


@pytest.mark.parametrize(
    "raw", [b'{"x":{"n":1,"n":0}}', b'{"x":NaN}', b'{"x":1e999}', b"[]", b"\xff"]
)
def test_should_refuse_ambiguous_nonfinite_and_nonobject_records(raw):
    with pytest.raises(links.VerificationError):
        links._decode(raw)


@pytest.mark.parametrize(
    "family,key,value",
    [
        (PILOT, "q.manifest_sha256", "e" * 64),
        (PILOT, "q.source_sha256", {}),
        (PILOT, "a.schema_id", "p63_replay_factor_audit_v1"),
        (PILOT, "a.elapsed_seconds", None),
        (REPLAY, "a.process_rss", {}),
        (SLEEP, "a.guarded_sleep_attempts", 15.0),
        (SLEEP, "a.process_rss.sample_count", True),
        (SLEEP_DEV, "a.reference_sha256", "f" * 64),
        (PARENT_DEV, "a.reference_file_sha256.request", "a" * 64),
        (PARENT_DEV, "a.work.rolled_back_events", 1),
        (SCHEDULE, "a.work.rejected_executed_replay_updates", 1),
        (COMBINED, "a.work.pid", 7),
        (PARENT, "a.work.guard_examples", None),
    ],
)
def test_should_refuse_wrong_or_missing_role_specific_values(family, key, value):
    plan = {name: (1, sha256(name.encode()).hexdigest()) for name in links.MEMBERS}
    req, audit = _pair(family, plan)
    target, *parts = key.split(".")
    owner = req if target == "q" else audit
    for item in parts[:-1]:
        owner = owner[item]
    owner[parts[-1]] = value
    with pytest.raises(ValueError):
        audit_summary(family, req, audit, plan)
