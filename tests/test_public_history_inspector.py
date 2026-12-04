"""Saved public-history evidence admission and offline publication, without learning."""

from copy import deepcopy
import json
from pathlib import Path
import sys
from typing import Any

import pytest

import scripts.build_key_door_inspector as cli
from src.app.key_door_inspector import _episode, project_key_door_report
from src.app.public_history_inspector_projection import project_public_history_report
import src.infra.key_door_inspector_files as files
from test_key_door_inspector_files import Page


ROOT = Path(__file__).resolve().parents[1]
CASES = (
    ("bounded-action-memory", "memory_live", ("observation_memory",)),
    ("action-memory-probes", "memory_probe", ("observation_memory",)),
    ("matched-history-live", "matched_live", ("bp", "pc", "neutral_cpc", "gated_cpc")),
)


def artifact(name: str) -> Path:
    return ROOT / "artifacts" / "runs" / (name + "-20261017") / "native.json"


def recorded_report(name: str) -> dict[str, Any]:
    source = artifact(name)
    if not source.is_file():
        pytest.skip(f"historical report unavailable: {source.name} in {source.parent.name}")
    return json.loads(source.read_text(encoding="utf-8"))


def literal_illegal_episode(
    method: str, updates: int = 0, context: str = "A", cue: int = 1
) -> dict[str, Any]:
    # At the bottom of the unrotated board, only the upward move is legal.
    observation = [0, -1, -1, -1, 0, 0, cue, 0]
    return dict(
        checkpoint_updates=updates,
        context=context,
        cue=cue,
        layout_partition="known_layout",
        source_role="train",
        status="complete",
        reason=None,
        state_unchanged=True,
        layout=dict(layout_id=context, rotation=0, branch_row=2, swap_keys=False, appearance=0),
        identity=dict(
            method=method,
            seed=17,
            actor_version="synthetic-fixture",
            task_sequence=["A", "B", "C", "A"],
            checkpoint_updates=updates,
            replay_enabled=False,
        ),
        execution_origin="live_environment",
        checkpoint_origin="owned_native_checkpoint",
        phase="evaluation",
        learning_active=False,
        num_classes=5,
        observation_dim=8,
        max_steps=12,
        transitions=[
            dict(
                observation=observation,
                next_observation=observation.copy(),
                legal_actions=[0],
                action=4,
                probabilities=[0.25, 0, 0, 0, 0.75],
                applied=False,
                reward=0,
                terminal=False,
            )
        ],
        steps_executed=0,
        prediction_calls_attempted=1,
        prediction_calls_returned=1,
        outcome="illegal_action",
        terminal=False,
        success=False,
        **{"return": 0},
    )


def memory_policy() -> dict[str, Any]:
    return dict(
        method="observation_memory",
        feature_dim=16,
        num_classes=5,
        max_entries=64,
        max_payload_bytes=10752,
    )


@pytest.fixture
def literal_memory_report() -> dict[str, Any]:
    """A valid partial report with independently constructed memory receipts."""
    policy = memory_policy()
    observations = []
    for updates in (0, 2, 4, 6, 8):
        entries = [{"features": [0] * 16, "counts": [8 * updates, 0, 0, 0, 0]}] if updates else []
        observations.append(
            dict(
                wake_updates=updates,
                native_updates=updates,
                native_training_examples=8 * updates,
                entries=len(entries),
                logical_payload_bytes=168 * len(entries),
                conflicting_keys=0,
                snapshot=dict(
                    policy=dict(policy),
                    entries=entries,
                    completed_updates=updates,
                    training_examples=8 * updates,
                ),
            )
        )
    return dict(
        status="incomplete",
        protocol=dict(
            protocol_id="local_key_door_bounded_action_memory_v1",
            methods=["observation_memory"],
            policy=dict(policy),
        ),
        total_seconds=1.0,
        observed_process_rss=dict(peak_bytes=1024),
        runs=[
            dict(
                status="incomplete",
                method="observation_memory",
                wake_updates=8,
                work=dict(score_forwards_completed=1),
                observations=observations,
                training_points=[dict(updates=0, scores={"A-red": dict(accuracy=0.5)})],
                live_episodes=[literal_illegal_episode("observation_memory")],
                live_work=dict(callback_attempts=1, callback_returns=1, applied_steps=0),
            )
        ],
    )


def scored_points(points: tuple[int, ...], contexts: tuple[str, ...]) -> list[dict[str, Any]]:
    return [
        dict(
            updates=point,
            mean_ce=1.0,
            mean_accuracy=0.25,
            exact_sequence_accuracy=0.0,
            scores={context: dict(ce=1.0, accuracy=0.25) for context in contexts},
        )
        for point in points
    ]


def probe_slots() -> list[dict[str, Any]]:
    return [
        dict(
            checkpoint_updates=origin,
            status="complete",
            native_updates_before=origin,
            native_training_examples_before=8 * origin,
            charged_updates=16,
            source_unchanged=True,
            state_unchanged=True,
            budget_binding_preserved=True,
            report=dict(
                status="complete",
                attempted_updates=16,
                completed_updates=16,
                attempted_training_examples=128,
                completed_training_examples=128,
                score_forward_calls_attempted=8,
                score_forward_calls_completed=8,
                checkpoints=scored_points((0, 4, 8, 16), ("E-red", "E-blue")),
            ),
        )
        for origin in (0, 8)
    ]


def complete_literal_report(name: str) -> dict[str, Any]:
    """Construct schema fixtures from fixed literals, without running a study."""
    mode, methods = next((mode, methods) for case, mode, methods in CASES if case == name)
    protocol_ids = {
        "memory_live": "local_key_door_bounded_action_memory_v1",
        "memory_probe": "local_key_door_bounded_action_memory_probe_v1",
        "matched_live": "local_key_door_matched_public_history_live_v1",
    }
    points = (0, 2, 4, 6, 8)
    contexts = tuple(f"{context}-{color}" for context in "ABC" for color in ("red", "blue"))
    stream: dict[str, Any] = dict(training_only=True, heldout=[], label_delay=1)
    stream["updates_per_method" if mode == "matched_live" else "updates"] = 8
    protocol: dict[str, Any] = dict(
        protocol_id=protocol_ids[mode],
        methods=list(methods),
        checkpoint_updates=list(points),
        task_sequence=["A", "B", "C", "A"],
        seed=17,
        stream=stream,
    )
    if mode == "matched_live":
        protocol.update(feature_dim=16, hidden_dim=8, num_classes=5)
    else:
        protocol["policy"] = memory_policy()

    rows = []
    for method in methods:
        observations: list[dict[str, Any]] = []
        for point in points:
            exposures = 8 * point
            observation: dict[str, Any] = dict(
                wake_updates=point,
                native_updates=point,
                native_training_examples=exposures,
            )
            if mode != "matched_live":
                entries = min(exposures, 48)
                snapshot_entries = [
                    dict(
                        features=[(index >> bit) & 1 for bit in range(16)],
                        counts=[1 + (exposures - entries if index == 0 else 0), 0, 0, 0, 0],
                    )
                    for index in range(entries)
                ]
                observation.update(
                    entries=entries,
                    logical_payload_bytes=168 * entries,
                    conflicting_keys=0,
                    snapshot=dict(
                        policy=memory_policy(),
                        entries=snapshot_entries,
                        completed_updates=point,
                        training_examples=exposures,
                    ),
                )
            observations.append(observation)
        row: dict[str, Any] = dict(
            method=method,
            status="complete",
            observations=observations,
            training_points=scored_points(points, contexts),
            stream_result=dict(
                completed_updates=8,
                training_examples=64,
                score_forward_calls=0,
                applied_updates=[dict(update_number=index) for index in range(1, 9)],
                evaluation_scope="training_only",
                checkpoints=[],
            ),
            wake_updates=8,
            native_score_returns=30,
            work=dict(
                score_forwards_attempted=30,
                score_forwards_completed=30,
                score_rows_attempted=240,
                score_rows_completed=240,
            ),
            source_unchanged=True,
            actor_unchanged=True,
            outcomes=dict(new_B_gain=0.0, new_C_gain=-0.125, retention_loss=0.0, return_gain=0.0),
        )
        if mode == "memory_probe":
            row["probes"] = probe_slots()
        else:
            episodes = [
                literal_illegal_episode(method, point, context, cue)
                for point in points
                for context in "ABC"
                for cue in (1, -1)
            ]
            for episode in episodes:
                episode["history_session_work"] = dict(
                    session_construction_attempts=1,
                    sessions_started=1,
                    attempted_steps=1,
                    encoded_frames=1,
                    native_prediction_returns=1,
                    completed_history_steps=1,
                )
            row.update(
                live_episodes=episodes,
                live_outcomes=[
                    dict(updates=point, success_rate=0.0, mean_return=0.0) for point in points
                ],
                live_sessions_started=30,
                live_work=dict(
                    sessions_started=30,
                    session_construction_attempts=30,
                    attempted_steps=30,
                    encoded_frames=30,
                    native_prediction_returns=30,
                    completed_history_steps=30,
                    callback_attempts=30,
                    callback_returns=30,
                    applied_steps=0,
                ),
            )
        rows.append(row)
    return dict(
        status="complete",
        protocol=protocol,
        runs=rows,
        collected_episodes=8,
        global_errors=[],
        pc_neutral_exact=None,
        final_data_constructed=False,
        scientific_advantage_verified=False,
        full_R42_complete=False,
        full_R43_complete=False,
    )


@pytest.fixture(params=("literal", "recorded"))
def report_origin(request: pytest.FixtureRequest) -> str:
    return request.param


def report_for(name: str, origin: str) -> dict[str, Any]:
    return recorded_report(name) if origin == "recorded" else complete_literal_report(name)


def at(document: Any, pointer: str) -> Any:
    value = document
    for token in pointer.split("/")[1:]:
        token = token.replace("~1", "/").replace("~0", "~")
        value = value[int(token)] if type(value) is list else value[token]
    return value


def replace(document: Any, pointer: str, value: Any) -> None:
    parent, _, token = pointer.rpartition("/")
    target = at(document, parent)
    if type(target) is list:
        target[int(token)] = value
    else:
        target[token] = value


@pytest.mark.parametrize("name,mode,methods", CASES)
def test_should_project_every_saved_method_episode_and_exact_source_pointer(
    report_origin: str, name: str, mode: str, methods: tuple[str, ...]
) -> None:
    source = report_for(name, report_origin)
    original = deepcopy(source)
    dto = project_public_history_report(original, source_label=name + ".json")
    assert dto["schema_id"] == "public_history_inspector_v1"
    assert dto["mode"] == mode and dto["origin"] == "recorded_artifact"
    assert dto["source_label"] == name + ".json" and dto["source"] == original
    assert dto["unknown"] == {
        "topology": None,
        "lineage": None,
        "sleep_proposals": None,
        "promotion": None,
    }
    assert [row["method"] for row in dto["runs"]] == list(methods)
    for index, row in enumerate(dto["runs"]):
        assert row["pointer"] == f"/runs/{index}"
        assert row["status"] == original["runs"][index]["status"]
        assert len(row["episodes"]) == (0 if mode == "memory_probe" else 30)
        for episode_index, episode in enumerate(row["episodes"]):
            assert episode["pointer"] == f"/runs/{index}/live_episodes/{episode_index}"
            assert at(original, episode["pointer"]) == episode["record"]
            assert episode["record"]["source_role"] == "train"
            assert len(episode["frames"]) == len(episode["record"]["transitions"]) + 1
    assert original == source
    assert project_key_door_report(original, source_label=name + ".json") == dto


@pytest.mark.parametrize("name,mode,methods", CASES)
def test_should_detach_the_full_original_and_projected_episode_values(
    report_origin: str, name: str, mode: str, methods: tuple[str, ...]
) -> None:
    source = report_for(name, report_origin)
    original = deepcopy(source)
    before = deepcopy(original)
    dto = project_public_history_report(original, source_label="owned.json")
    original["runs"][0]["observations"][-1]["native_updates"] = 999
    assert dto["source"] == before
    dto["source"]["runs"][0]["observations"][-1]["native_updates"] = 888
    assert original["runs"][0]["observations"][-1]["native_updates"] == 999
    if mode != "memory_probe":
        record = dto["runs"][0]["episodes"][0]["record"]
        record["transitions"][0]["probabilities"][0] = 7
        assert original["runs"][0]["live_episodes"][0] == before["runs"][0]["live_episodes"][0]
        assert dto["source"]["runs"][0]["live_episodes"][0] == before["runs"][0]["live_episodes"][0]
    assert source == before


def test_should_preserve_neural_negatives_and_raw_illegal_action_probabilities(report_origin):
    report = report_for("matched-history-live", report_origin)
    dto = project_public_history_report(report, source_label="negative.json")
    assert len(dto["runs"]) == 4
    assert any(row["outcomes"]["new_C_gain"] < 0 for row in report["runs"])
    for original, projected in zip(report["runs"], dto["runs"], strict=True):
        assert (
            dto["source"]["runs"][report["runs"].index(original)]["outcomes"]
            == original["outcomes"]
        )
        assert all(point["success_rate"] == 0 for point in original["live_outcomes"])
        illegal = next(
            ep for ep in projected["episodes"] if ep["record"]["outcome"] == "illegal_action"
        )
        decision = illegal["record"]["transitions"][-1]
        assert decision["action"] not in decision["legal_actions"]
        assert any(
            probability > 0
            for action, probability in enumerate(decision["probabilities"])
            if action not in decision["legal_actions"]
        )
        assert decision["applied"] is False
    assert dto["source"]["runs"][-1]["method"] == "gated_cpc"
    assert dto["source"]["runs"][-1]["observations"][-1] == report["runs"][-1]["observations"][-1]


def test_should_preserve_probe_origins_charges_and_nulls_without_inventing_live_playback(
    report_origin,
):
    report = report_for("action-memory-probes", report_origin)
    dto = project_public_history_report(report, source_label="assay.json")
    row = dto["source"]["runs"][0]
    assert dto["runs"][0]["episodes"] == [] and "live_episodes" not in row
    assert [slot["checkpoint_updates"] for slot in row["probes"]] == [0, 8]
    for slot in row["probes"]:
        assert slot["charged_updates"] == 16
        assert slot["report"]["completed_updates"] == 16
        assert slot["report"]["completed_training_examples"] == 128
        assert slot["report"]["score_forward_calls_completed"] == 8
        assert [point["updates"] for point in slot["report"]["checkpoints"]] == [0, 4, 8, 16]
        assert "logical_payload_bytes" not in slot["report"]
    assert row["observations"][-1]["entries"] == 48
    assert row["observations"][-1]["logical_payload_bytes"] == 8064
    assert dto["source"]["pc_neutral_exact"] is None


def test_should_require_the_explicit_public_history_selector_for_raw_train():
    raw = literal_illegal_episode("bp")
    with pytest.raises(ValueError, match="TRAIN"):
        _episode(raw, "/raw")
    with pytest.raises(ValueError):
        _episode(raw, "/raw", train=True, public_history=True)
    assert _episode(raw, "/raw", public_history=True)["record"] == raw


@pytest.mark.parametrize("status", ["incomplete", "failed", "not_run"])
@pytest.mark.parametrize("missing", [False, True])
def test_should_preserve_partial_rows_and_missing_or_recorded_nulls_without_fabrication(
    literal_memory_report, status, missing
):
    report = literal_memory_report
    report["status"] = status
    report["runs"] = [{"method": "observation_memory", "status": status, "reason": "not observed"}]
    if not missing:
        report["runs"][0].update(observations=None, stream_result=None, live_episodes=None)
    dto = project_public_history_report(report, source_label="partial.json")
    assert dto["source"] == report
    assert dto["runs"][0]["status"] == status and dto["runs"][0]["episodes"] == []
    assert ("observations" not in dto["source"]["runs"][0]) is missing


def test_should_preserve_failed_and_unreached_episode_slots_and_paid_work(literal_memory_report):
    report = literal_memory_report
    report["status"] = "incomplete"
    row = report["runs"][0]
    row.update(status="failed", reason="recorded prediction failure", live_outcomes=None)
    failed = deepcopy(row["live_episodes"][0])
    failed.update(status="failed", reason="recorded failure", state_unchanged=None)
    not_run = dict(
        checkpoint_updates=0,
        context="A",
        cue=-1,
        layout_partition="known_layout",
        source_role="train",
        status="not_run",
        reason=None,
        state_unchanged=None,
        layout=None,
    )
    row["live_episodes"] = [failed, not_run]
    dto = project_public_history_report(report, source_label="paid-partial.json")
    assert dto["source"]["runs"][0]["live_work"] == row["live_work"]
    assert [ep["record"]["status"] for ep in dto["runs"][0]["episodes"]] == ["failed", "not_run"]
    assert dto["runs"][0]["episodes"][1]["frames"] == []


@pytest.mark.parametrize(
    "pointer,value",
    [
        ("/protocol/protocol_id", "local_key_door_bounded_action_memory_v2"),
        ("/status", None),
        ("/runs/0/status", "won"),
        ("/runs/0/method", "bp"),
        ("/protocol/methods", ["observation_memory", "bp"]),
        ("/total_seconds", float("nan")),
        ("/observed_process_rss/peak_bytes", -1),
        ("/runs/0/wake_updates", True),
        ("/runs/0/work/score_forwards_completed", -1),
        ("/runs/0/observations/4/native_updates", False),
        ("/runs/0/observations/4/entries", 65),
        ("/runs/0/observations/4/logical_payload_bytes", 10753),
        ("/runs/0/observations/4/conflicting_keys", -1),
        ("/runs/0/observations/4/snapshot/policy/feature_dim", 8),
        ("/runs/0/observations/4/snapshot/policy/max_entries", 128),
        ("/runs/0/observations/4/snapshot/entries/0/features", [0] * 15),
        ("/runs/0/observations/4/snapshot/entries/0/counts", [True, 0, 0, 0, 0]),
        ("/runs/0/observations/4/snapshot/entries/0/counts/0", -1),
        ("/runs/0/training_points/0/scores/A-red/accuracy", 1.01),
        ("/runs/0/live_episodes/0/source_role", "final_test"),
        ("/runs/0/live_episodes/0/transitions/0/probabilities/0", float("inf")),
    ],
)
def test_should_refuse_malformed_known_fields_in_saved_memory_evidence(
    literal_memory_report, pointer, value
):
    report = literal_memory_report
    project_public_history_report(report, source_label="before-corruption.json")
    replace(report, pointer, value)
    with pytest.raises(ValueError):
        project_public_history_report(report, source_label="corrupt.json")


@pytest.mark.parametrize("kind", ["duplicate", "unknown", "reordered", "missing"])
def test_should_refuse_complete_matched_reports_with_wrong_method_identity_or_slots(kind):
    report = complete_literal_report("matched-history-live")
    project_public_history_report(report, source_label="before-corruption.json")
    if kind == "duplicate":
        report["runs"][1]["method"] = "bp"
    elif kind == "unknown":
        report["runs"][1]["method"] = "inactive_hidden_control"
    elif kind == "reordered":
        report["runs"].reverse()
    else:
        report["runs"].pop()
    with pytest.raises(ValueError):
        project_public_history_report(report, source_label="wrong-methods.json")


@pytest.mark.parametrize(
    "pointer,value",
    [
        ("/runs/0/probes/0/charged_updates", False),
        ("/runs/0/probes/0/report/completed_updates", 0),
        ("/runs/0/probes/0/report/completed_training_examples", 127),
        ("/runs/0/probes/0/report/score_forward_calls_completed", 7),
        ("/runs/0/probes/1/checkpoint_updates", 0),
    ],
)
def test_should_refuse_probe_work_or_checkpoint_contradictions_in_complete_reports(pointer, value):
    report = complete_literal_report("action-memory-probes")
    project_public_history_report(report, source_label="before-corruption.json")
    replace(report, pointer, value)
    with pytest.raises(ValueError):
        project_public_history_report(report, source_label="corrupt-probe.json")


@pytest.mark.parametrize(
    "field,maximum", [("live_episodes", 30), ("observations", 5), ("training_points", 5)]
)
def test_should_refuse_excess_recorded_arrays_without_truncating_evidence(
    literal_memory_report, field, maximum
):
    report = literal_memory_report
    project_public_history_report(report, source_label="before-expansion.json")
    row = report["runs"][0]
    row[field] = [deepcopy(row[field][0]) for _ in range(maximum + 1)]
    with pytest.raises(ValueError):
        project_public_history_report(report, source_label="oversized-array.json")


@pytest.mark.parametrize("name,mode,methods", CASES)
def test_should_build_saved_report_offline_without_modifying_its_source(
    report_origin, tmp_path, name, mode, methods
):
    report = report_for(name, report_origin)
    if report_origin == "recorded":
        source = artifact(name)
    else:
        source = tmp_path / "native.json"
        source.write_text(json.dumps(report), encoding="utf-8")
    before = source.read_bytes()
    output = tmp_path / (name + ".html")
    files.write_key_door_inspector(source, output)
    page = Page(output.read_text(encoding="utf-8"))
    payload = page.payload()
    assert payload == project_public_history_report(report, source_label=source.name)
    assert source.read_bytes() == before
    for _, attributes in page.tags:
        for key in ("src", "href"):
            value = attributes.get(key)
            assert value is None or not value.lower().startswith(("https:", "http:", "//"))
    with pytest.raises(FileExistsError):
        files.write_key_door_inspector(source, output)
    assert source.read_bytes() == before


def test_should_escape_source_labels_and_recorded_reasons_as_inert_json(literal_memory_report):
    danger = '</script><img id="injected" src="x" onerror="alert(1)"> & < >'
    report = literal_memory_report
    report["runs"][0]["reason"] = danger
    dto = project_public_history_report(report, source_label=danger)
    page = Page(files.render_key_door_inspector(dto).decode("utf-8"))
    assert page.payload() == dto
    assert not any(attributes.get("id") == "injected" for _, attributes in page.tags)
    embedded = "".join(page.payload_parts)
    assert "<" not in embedded and ">" not in embedded and "&" not in embedded


def test_should_refuse_unverified_separate_resources_and_preserve_existing_files(
    literal_memory_report, tmp_path
):
    source = tmp_path / "literal-memory.json"
    source.write_text(json.dumps(literal_memory_report), encoding="utf-8")
    resources = source.with_name("native-resources.json")
    resources.write_text("{}", encoding="utf-8")
    output = tmp_path / "uncreated" / "inspector.html"
    with pytest.raises(ValueError):
        project_public_history_report(
            literal_memory_report,
            source_label=source.name,
            resources={},
            resource_label="other.json",
        )
    with pytest.raises(ValueError):
        files.write_key_door_inspector(source, output, resource_artifact=resources)
    assert not output.parent.exists()
    before = source.read_bytes()
    with pytest.raises(ValueError):
        files.write_key_door_inspector(source, source)
    assert source.read_bytes() == before


def test_should_refuse_more_than_eight_mebibytes_before_any_output(tmp_path):
    source = tmp_path / "too-large.json"
    with source.open("wb") as stream:
        stream.write(b"{}")
        stream.truncate(8 * 1024**2 + 1)
    output = tmp_path / "uncreated" / "inspector.html"
    with pytest.raises(ValueError):
        files.write_key_door_inspector(source, output)
    assert not output.parent.exists()


@pytest.mark.parametrize("recorded_study", [False, True], ids=["literal", "recorded"])
def test_should_route_the_existing_builder_cli_to_the_new_saved_report_projection(
    tmp_path, monkeypatch, capsys, recorded_study
):
    if recorded_study:
        source = artifact("action-memory-probes")
        if not source.exists():
            pytest.skip("recorded study artifact unavailable; historical export unverified")
    else:
        source = tmp_path / "literal-probe.json"
        source.write_text(
            json.dumps(
                dict(
                    status="incomplete",
                    protocol=dict(protocol_id="local_key_door_bounded_action_memory_probe_v1"),
                    runs=[dict(method="observation_memory", status="not_run")],
                )
            ),
            encoding="utf-8",
        )
    output = tmp_path / "probe.html"
    monkeypatch.setattr(
        sys,
        "argv",
        ["build_key_door_inspector", "--source-artifact", str(source), "--output", str(output)],
    )
    cli.main()
    result = json.loads(capsys.readouterr().out)
    assert result["source"] == str(source.resolve())
    assert result["output"] == str(output.resolve())
    assert result["bytes"] == output.stat().st_size
    payload = Page(output.read_text(encoding="utf-8")).payload()
    assert payload["mode"] == "memory_probe"
    assert payload["source"] == json.loads(source.read_text(encoding="utf-8"))
    assert payload["runs"][0]["episodes"] == []


def test_should_refuse_partial_snapshot_from_a_different_observed_checkpoint(literal_memory_report):
    report = literal_memory_report
    report["status"] = "incomplete"
    row = report["runs"][0]
    row["status"] = "failed"
    initial_snapshot = deepcopy(row["observations"][0]["snapshot"])
    row["observations"] = [dict(wake_updates=2, snapshot=initial_snapshot)]
    with pytest.raises(ValueError, match="clock"):
        project_public_history_report(report, source_label="wrong-clock.json")
