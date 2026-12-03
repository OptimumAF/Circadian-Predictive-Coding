"""One fixed TRAIN-prefix health diagnosis using existing stream/diagnostic ports."""

import argparse
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import pickle
from time import monotonic
from typing import Any

import numpy as np

from src.adapters import minigrid_learning_pilot as shared
from src.adapters import minigrid_public_cue_health as health
from src.adapters.minigrid_public_cue_recurrent_learner import METHOD, PublicCueRecurrentLearner
from src.adapters.minigrid_public_cue_recurrent_pilot import _typed_sources
from src.adapters.minigrid_policy_evaluation import _return_budget_guard
from src.app.toy_execution_budget import ToyBudgetSession, ToyExecutionBudget
from src.core.learner_ports import TrainingUpdateFailed
from src.infra.local_result_json import encode_bounded_local_json
from src.shared.process_memory import ProcessRssSampler
from src.shared.torch_runtime import require_torch


def describe() -> dict[str, Any]:
    return dict(
        protocol_id="public_cue_mean_TRAIN_A32_hidden_health_dynamics_v1",
        question="does ordinary TRAIN change hidden activity/saturation/rank by the known negative A32prefix?",
        method=METHOD,
        seed=17,
        heads=2,
        hidden_dim=8,
        raw_features=148,
        classes=7,
        learning_rate=0.03,
        momentum=0.9,
        max_episode_steps=16,
        training="first32 original recurring TRAIN packets, A alternating blue/red; existing delayed stream",
        updates=32,
        training_rows=288,
        per_head_updates=16,
        per_head_rows=144,
        label_delay=1,
        health_points=[0, 32],
        evaluation="all fitting precedes both six-original-TRAIN health readouts; no native games/teacher scores",
        planned_work=dict(
            health_reads=12,
            health_forward_calls=108,
            health_forward_rows=108,
            health_svd=12,
            hidden_array_bytes_returned=6912,
            training_forward_calls=32,
            training_forward_rows=288,
            backwards=32,
            optimizer_steps=32,
            games=0,
            replay=0,
            probes=0,
            final=0,
        ),
        metrics="existing1e-3dead/.99saturation/centered singular-value entropy rank; report ALLsix before/after and signedpost-minus-cold",
        limits=dict(
            body_seconds=180,
            training_lifetime_seconds=150,
            readout_seconds=200,
            hard_process_rss_bytes=512 * 1024**2,
            port_rss_bytes=768 * 1024**2,
            json_bytes=1024**2,
            threads=1,
        ),
        limitations="TRAIN/single seed; representation diagnosis only, not task success, causal plasticity, heldout/CPC/retention/recovery/release; old132negative and all spent runs retained",
    )


def deltas(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if (
        len(records) != 2
        or [r["updates"] for r in records] != [0, 32]
        or any(r["status"] != "complete" for r in records)
    ):
        raise ValueError("health deltas require both complete declared points")
    result = []
    fields = (
        "active_fraction",
        "dead_fraction",
        "saturated_fraction",
        "mean_absolute_activity",
        "feature_effective_rank",
    )
    for i, (before, after) in enumerate(
        zip(records[0]["scores"], records[1]["scores"], strict=True)
    ):
        context, head = ("A", "B", "C_train")[i // 2], i % 2
        if (before["context"], before["head"], before["episode_id"]) != (
            after["context"],
            after["head"],
            after["episode_id"],
        ) or (before["context"], before["head"]) != (context, head):
            raise ValueError("original health packet/head identities differ")
        result.append(
            dict(
                context=context,
                head=head,
                changes={
                    key: after["metrics"][0][key] - before["metrics"][0][key] for key in fields
                },
            )
        )
    if len(result) != 6:
        raise ValueError("all six original TRAIN traces are required")
    return result


def run_case(episodes) -> dict[str, Any]:
    started = monotonic()
    protocol = describe()
    sources = _typed_sources(episodes)  # All data/roles before optional native import.
    packets = shared._packets(sources)[:32]
    signatures = [(v, shared._signature(v)) for v in (sources, packets)]
    torch = require_torch()
    torch_rng, numpy_rng = torch.get_rng_state().clone(), pickle.dumps(np.random.get_state())
    row = shared._row(METHOD)
    for key in ("final_evaluation", "readouts"):
        row.pop(key)
    records: list[dict[str, Any]] = []
    report: dict[str, Any] = dict(
        protocol=protocol,
        status="running",
        reason=None,
        training=row,
        health=records,
        health_failure=None,
        deltas=None,
        preservation=None,
        failure_work=None,
        training_budget=None,
        readout_budget=None,
        readback_error=None,
    )
    protocol_bytes, records_bytes = (
        pickle.dumps(protocol, protocol=5),
        pickle.dumps(records, protocol=5),
    )
    row_bytes = None
    arm = readout = None
    owners: dict[str, Any] = {}
    failure_health = None

    def boundary():
        if (
            monotonic() - started > 180
            or memory.peak_bytes is None
            or memory.peak_bytes > 512 * 1024**2
        ):
            raise ValueError("original whole diagnosis time/RSS cap exceeded")
        if (
            report["protocol"] is not protocol
            or pickle.dumps(protocol, protocol=5) != protocol_bytes
            or report["training"] is not row
            or row_bytes is not None
            and pickle.dumps(row, protocol=5) != row_bytes
            or report["health"] is not records
            or pickle.dumps(records, protocol=5) != records_bytes
            or any(not shared._check_signature(v, s) for v, s in signatures)
            or arm is not None
            and any(arm.get(k) is not v for k, v in owners.items())
            or pickle.dumps(np.random.get_state()) != numpy_rng
            or not bool(torch.equal(torch.get_rng_state(), torch_rng))
        ):
            raise ValueError("original diagnosis source/paid evidence/runtime/RNG changed")

    def guard():
        boundary()
        if arm is not None:
            arm["guard"]()
        boundary()

    with ProcessRssSampler() as memory:
        try:
            arm = shared._train_arm(
                row,
                packets,
                memory,
                started + 150,
                boundary,
                learner_factory=lambda method: (
                    PublicCueRecurrentLearner() if method == METHOD else _refuse()
                ),
                checkpoint_updates=(0, 32),
            )
            owners = {key: arm[key] for key in ("source", "states", "stream", "budget", "guard")}
            row_bytes = pickle.dumps(row, protocol=5)
            guard()
            if [n for n, _ in arm["states"]] != [0, 32]:
                raise ValueError("diagnosis lost original bounded0/32 checkpoints")
            readout = ToyBudgetSession(
                ToyExecutionBudget(
                    max_training_updates=0,
                    max_replay_examples=0,
                    max_wall_seconds=200,
                    max_process_rss_bytes=768 * 1024**2,
                ),
                monotonic,
            )
            readout.attach_memory(memory)
            readout_guard = _return_budget_guard(readout)
            for point, saved in arm["states"]:
                guard()
                readout_guard()
                try:
                    failure_health = health.read_checkpoint_health(
                        arm["source"],
                        saved,
                        updates=point,
                        sources=sources,
                        budget=readout,
                        check_boundary=guard,
                    )
                except health.ActivationHealthFailed as error:
                    failure_health = deepcopy(error.report)
                    raise
                guard()
                records.append(failure_health)
                records_bytes = pickle.dumps(records, protocol=5)
                failure_health = None
                guard()
                readout_guard()
            report["deltas"] = deltas(records)
            readout.complete_memory()
            readout_guard()
            guard()
            report["status"], report["preservation"] = "complete", True
        except Exception as error:
            report.update(
                status="incomplete", reason=f"{type(error).__name__}: {error}", deltas=None
            )
            if isinstance(error, TrainingUpdateFailed):
                report["failure_work"] = deepcopy(error.work)
        finally:
            try:
                guard()
            except Exception as error:
                report.update(
                    status="incomplete",
                    preservation=None,
                    deltas=None,
                    readback_error=f"{type(error).__name__}: {error}",
                )
            if arm is not None:
                b = arm["budget"]
                report["training_budget"] = dict(
                    limits=asdict(b.budget),
                    started_at=b.started_at,
                    last_clock=b.last_clock,
                    updates=b.updates_completed,
                    replay=b.replay_examples_completed,
                )
            if readout is not None:
                report["readout_budget"] = dict(
                    limits=asdict(readout.budget),
                    started_at=readout.started_at,
                    last_clock=readout.last_clock,
                    updates=readout.updates_completed,
                    replay=readout.replay_examples_completed,
                )
            report["observed_rss"] = asdict(memory.snapshot())
    report["numpy_rng_unchanged"] = pickle.dumps(np.random.get_state()) == numpy_rng
    report["torch_rng_unchanged"] = bool(torch.equal(torch.get_rng_state(), torch_rng))
    if not report["numpy_rng_unchanged"] or not report["torch_rng_unchanged"]:
        report.update(status="incomplete", preservation=None, deltas=None)
    report["health"] = pickle.loads(records_bytes)
    report["health_failure"] = deepcopy(failure_health)
    if row_bytes is not None:
        report["training"] = pickle.loads(row_bytes)
    report["seconds"] = monotonic() - started
    return report


def _refuse():
    raise ValueError("diagnosis refuses a different learner")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--describe", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.describe:
        if args.output is not None:
            parser.error("describe does not export a run")
        print(json.dumps(describe(), indent=2))
        return 0
    if args.output is None or args.output.exists():
        parser.error("one new output path required; preserve prior runs")
    from src.infra.minigrid_affine_example import example_affine_training
    from scripts.run_minigrid_linear_fit_control import read_training_sources

    with example_affine_training() as path:
        episodes = read_training_sources(
            path,
            raw_frames=True,
            expected_sha256="5a368cfa8d4d7326d5d3ab4d6663a0e8e35e1e660968a68212e627ba9203d508",
        )
    report = run_case(episodes)
    payload = encode_bounded_local_json(report, max_bytes=1024**2)
    with args.output.open("xb") as handle:
        handle.write(payload)
    print(json.dumps(dict(status=report["status"], bytes=len(payload), output=str(args.output))))
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
