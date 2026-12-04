"""One prospectively budgeted complete-B22 memory repair/retention case.

Artifact-local composition of accepted inputs, stream and frozen native ports.
No new collector, learner, labels, optimizer, probes, final access or promotion.
"""

from dataclasses import asdict
import json
from pathlib import Path
import sys
from time import monotonic
from typing import Any

STAGE = Path(__file__).resolve().parent
sys.path.insert(0, str(STAGE.parents[2]))

from scripts.diagnose_pick19_memory import (  # noqa: E402
    MEMORY,
    MEMORY_SHA256,
    _read,
    _require_sources,
    read_pick19_inputs,
)
from scripts.maniskill_continuous_smoke import run_frozen_rollout  # noqa: E402
from scripts.push_cube_continuation_study import (  # noqa: E402
    _pin_push_nearest,
    _require_push_nearest,
    _same_push_reset,
    roll_push,
)
from scripts.push_cube_memory_control import (  # noqa: E402
    _encoded,
    _pick_reset,
    _read_saved,
    _rejected,
    _require_native,
    _summary,
)
from src.adapters.continuous_stream_sequence import run_sequence  # noqa: E402
from src.core.pick_cube_taskspace_history import PickCubeTaskSpaceHistoryRecipe  # noqa: E402

SCENES = ("pick19", "pick17", "pick20", "push17")


def run():
    output = STAGE / "run.json"
    paths = {scene: STAGE / f"{scene}.json" for scene in SCENES if scene != "push17"}
    if any(
        p.exists() or p.is_symlink()
        for p in (output, output.with_suffix(".failure.json"), *paths.values())
    ):
        raise ValueError("one-use B22 case requires fresh outputs")
    started = monotonic()
    report: dict[str, Any] = dict(
        protocol="complete_b22_after_198_memory_repair_v1",
        complete=False,
        error=None,
        scenes=list(SCENES),
        attempted=[],
        returned=[],
        native=[],
        source_bytes_unchanged=False,
        unreturned_stage_work_unknown=False,
        work=dict(
            source_reads=dict(attempts=0, returns=0, bytes=0),
            reference_reads=dict(attempts=0, returns=0, bytes=0),
            saved_reads=dict(attempts=0, returns=0, bytes=0),
            neural_initializations=0,
            random_draws=0,
            empirical_fits=0,
            optimizer_updates=0,
            teacher_queries=0,
            probe_updates=0,
            final_reads=0,
        ),
    )
    native = report["native"]
    proof: list[Any] = []
    stream_pin = None
    readout = None
    readout_pin = None
    last_saved = None
    input_seal = None
    tail = lambda: None

    def save():
        nonlocal last_saved
        if last_saved is not None and output.read_bytes() != last_saved:
            raise ValueError("preceding paid main capture was replaced")
        tail()
        raw = _encoded(report) + b"\n"
        if len(raw) > 3 * 1024**2:
            raise ValueError("B22 main exceeds3MiB")
        with output.open("xb" if last_saved is None else "wb") as handle:
            handle.write(raw)
        last_saved = raw

    def restore_paid():
        for owner, raw, seal, path, saved, holder in proof:
            if owner.get("report") is not raw or _rejected(raw) != json.loads(seal):
                report.setdefault("rejected_prior_evidence", []).append(_rejected(owner))
            owner.clear()
            owner.update(scene=SCENES[len(restored)], report=json.loads(seal))
            restored.append(owner)
        report["native"] = restored
        if stream_pin is not None:
            report["stream"] = json.loads(stream_pin[1])
        if input_seal is not None:
            report["inputs"], report["sources"], report["baseline"] = json.loads(input_seal)

    restored: list[Any] = []
    save()
    try:
        report["attempted"].append("admission")
        b22, b50, trace, bank, indices, receipt = read_pick19_inputs(
            work=report["work"]["source_reads"]
        )
        reference = json.loads(_read(MEMORY, MEMORY_SHA256, report["work"]["reference_reads"]))
        baseline = reference["readouts"][1]["scenes"]
        records = (*bank, ("b22", b22))
        if len({e.episode_id for _, e in records}) != 7:
            raise ValueError("complete B22 identity must be distinct from the198 bank")
        report.update(
            inputs=[dict(group=name, episode=asdict(e)) for name, e in records],
            sources=receipt,
            baseline={scene: _summary(baseline[scene], push=scene == "push17") for scene in SCENES},
        )
        input_seal = _encoded((report["inputs"], report["sources"], report["baseline"]))
        report["returned"].append("admission")
        expected_features = [list(t.observation) for _, e in records for t in e.transitions]
        expected_actions = [list(t.action) for _, e in records for t in e.transitions]

        def pure():
            if (
                report["protocol"] != "complete_b22_after_198_memory_repair_v1"
                or report["scenes"] != list(SCENES)
                or report["native"] is not native
                or len(native) != len(proof)
                or _encoded((report["inputs"], report["sources"], report["baseline"])) != input_seal
            ):
                raise ValueError("admitted B22 inputs or paid evidence prefix changed")
            for index, (item, (owner, raw, seal, path, saved, holder)) in enumerate(
                zip(native, proof, strict=True)
            ):
                if (
                    item is not owner
                    or item["scene"] != SCENES[index]
                    or item["report"] is not raw
                    or _encoded(raw) != seal
                    or (holder is not None and holder.report is not raw)
                ):
                    raise ValueError("preceding paid native report changed or was replaced")
            if stream_pin is not None and (
                report.get("stream") is not stream_pin[0]
                or _encoded(report["stream"]) != stream_pin[1]
            ):
                raise ValueError("paid stream evidence changed")
            if "outcomes" in report and report["outcomes"] != {
                item["scene"]: _summary(item["report"], push=item["scene"] == "push17")
                for item in native
            }:
                raise ValueError("derived outcomes changed from paid native reports")
            if "comparisons" in report and report["comparisons"] != {
                scene: {
                    key: float(report["outcomes"][scene][key])
                    - float(report["baseline"][scene][key])
                    for key in ("final_success", "any_success", "sparse_return")
                }
                for scene in SCENES
            }:
                raise ValueError("fixed comparison direction or values changed")
            if readout is not None:
                _require_push_nearest(readout, readout_pin, observe=False)

        tail = pure

        def guard():
            pure()
            if report["work"]["source_reads"]["attempts"] + 2 > 128:
                raise ValueError("B22 source guard read allowance exhausted")
            _require_sources(receipt, report["work"]["source_reads"])
            for owner, raw, seal, path, saved, holder in proof:
                if path is not None and _read_saved(path, report["work"]["saved_reads"]) != saved:
                    raise ValueError("preceding saved native evidence changed")
            pure()

        observed = False

        def observe(learner, metadata):
            nonlocal observed, readout, readout_pin
            guard()
            if metadata["phase"] != "after_release" or metadata["packet_index"] != 5:
                return dict(native_readout=False)
            if observed or (
                metadata["tick"],
                metadata["prototype_rows"],
                metadata["completed_updates"],
            ) != (17, 220, 7):
                raise ValueError("B22 readout must be the sole final220 checkpoint")
            observed = True
            readout, readout_pin = learner, _pin_push_nearest(learner)
            state = readout_pin[5]
            if (
                state.prototype_features.tolist() != expected_features
                or state.prototype_actions.tolist() != expected_actions
            ):
                raise ValueError("220 bank changed original append order or targets")
            for scene in SCENES:
                guard()
                _require_push_nearest(learner, readout_pin)
                report["attempted"].append(scene)
                save()
                push = scene == "push17"
                path = None if push else paths[scene]
                holder = None
                if push:
                    raw = roll_push(learner, label="complete-b22-retain-push17")
                else:
                    assert path is not None
                    holder = run_frozen_rollout(
                        path,
                        learner=learner,
                        train_seed=int(scene[4:]),
                        action_history_recipe=PickCubeTaskSpaceHistoryRecipe(mode="executed"),
                    )
                    raw = holder.report
                report["returned"].append(scene)
                # Seal the current paid return before source/file observer calls.
                # A later matching file cannot authenticate changed birth content.
                raw_seal = _encoded(raw)
                report["pending_paid_return"] = dict(scene=scene, report=json.loads(raw_seal))
                guard()
                if _encoded(raw) != raw_seal or (holder is not None and holder.report is not raw):
                    raise ValueError("current paid native return changed during source readback")
                saved = None if path is None else _read_saved(path, report["work"]["saved_reads"])
                pure()
                if _encoded(raw) != raw_seal or (holder is not None and holder.report is not raw):
                    raise ValueError("current paid native return changed during saved readback")
                item = dict(scene=scene, report=raw)
                native.append(item)
                proof.append((item, raw, raw_seal, path, saved, holder))
                save()  # preserve the paid return before endpoint acceptance
                del report["pending_paid_return"]
                guard()
                if holder is not None and (
                    holder.corrections is not None
                    or saved is None
                    or json.loads(saved) != json.loads(_encoded(raw))
                ):
                    raise ValueError("frozen Pick result or exclusive saved report differs")
                _require_native(raw, push=push, updates=7, rows=220)
                same_reset = (
                    _same_push_reset(raw, baseline[scene])
                    if push
                    else _encoded(_pick_reset(raw)) == _encoded(_pick_reset(baseline[scene]))
                )
                if not same_reset:
                    raise ValueError("native initial reset differs from accepted198 endpoint")
            return dict(
                native_readout=True,
                summaries={
                    item["scene"]: _summary(item["report"], push=item["scene"] == "push17")
                    for item in native
                },
            )

        report["attempted"].append("stream")
        report["stream"] = run_sequence(
            records[0][1],
            tuple(e for _, e in records[1:]),
            observer=observe,
            fixed_input=True,
            maximum_releases=6,
        )
        stream_pin = report["stream"], _encoded(report["stream"])
        report["returned"].append("stream")
        save()
        guard()
        stream = report["stream"]
        if (
            not observed
            or len(proof) != 4
            or stream["complete"] is not True
            or stream["release_scope"]["maximum_releases"] != 6
            or stream["experiment_state"] != dict(completed_updates=6, next_tick=18)
            or stream["model_state"]
            != dict(
                source_publications=1,
                candidate_publications=7,
                candidate_prototype_rows=220,
                durable_checkpoint=False,
            )
            or len(stream["checkpoints"]) != 13
            or len(stream["applied"]) != 6
            or stream["work"]["validated_updates"] != 6
        ):
            raise ValueError("complete six-release stream and allfour scenes required")
        for index, paid in enumerate(stream["applied"]):
            if (
                paid["observed_at"],
                paid["arrived_at"],
                paid["applied_at"],
                paid["update_number"],
                paid["episode_id"],
            ) != (
                3 * index,
                3 * index + 2,
                3 * index + 2,
                index + 1,
                records[index + 1][1].episode_id,
            ):
                raise ValueError("permanent arrival charge or identity changed")
        report["outcomes"] = {
            item["scene"]: _summary(item["report"], push=item["scene"] == "push17")
            for item in native
        }
        report["comparisons"] = {
            scene: {
                key: float(report["outcomes"][scene][key]) - float(report["baseline"][scene][key])
                for key in ("final_success", "any_success", "sparse_return")
            }
            for scene in SCENES
        }
        report["interpretation"] = (
            "after220-minus-accepted198; fixed known TRAIN resets; extra labels/storage/appends, unequal computation; no CPC/generalization/reliability claim"
        )
        report["elapsed_seconds"] = monotonic() - started
        guard()
        report["source_bytes_unchanged"] = True
        report["complete"] = True
    except Exception as error:
        report["complete"] = False
        report["error"] = dict(type=type(error).__name__, message=str(error)[:1024])
        report["unreturned_stage_work_unknown"] = any(
            item not in report["returned"] for item in report["attempted"]
        )
        restore_paid()
        tail = lambda: None
    if "elapsed_seconds" not in report:
        report["elapsed_seconds"] = monotonic() - started
    try:
        save()
    except Exception as error:
        report["complete"] = False
        report["capture_error"] = str(error)[:1024]
        restored.clear()
        restore_paid()
        with output.with_suffix(".failure.json").open("xb") as handle:
            handle.write(_encoded(report) + b"\n")
    return report


if __name__ == "__main__":
    result = run()
    print(json.dumps({key: result[key] for key in ("complete", "error", "elapsed_seconds")}))
    raise SystemExit(0 if result["complete"] else 1)
