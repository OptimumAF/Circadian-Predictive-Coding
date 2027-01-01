"""Cross-fit route readouts without any instance of the test turn strings."""

import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

from scripts import minigrid_combined_probes as composite
from scripts import minigrid_delay_probes as delays
from scripts import minigrid_forward_probes as movement
from scripts import minigrid_key_invariance as keys
from scripts import minigrid_length_probes as corridors
from scripts import run_minigrid_exit_bend as bend
from scripts import run_minigrid_exit_geometry as geometry
from scripts import run_minigrid_exit_memory as prior
from scripts import run_minigrid_exit_switchback as routes
from scripts import run_minigrid_key_balance as balance
from scripts import run_minigrid_matched_transfer as matched
from scripts import run_minigrid_recurrent_transfer as base
from scripts.minigrid_turn_folds import fold, pattern, split_demos
from scripts.run_minigrid_cue_reward import CUES
from scripts.run_minigrid_key_balance import Row
from src.adapters.minigrid_exit_bend import UPDATES, bend_view
from src.adapters.minigrid_exit_coordinates import components
from src.adapters.minigrid_exit_factors import AlignedRecall, FactorRecall, LocalRecall
from src.adapters.minigrid_exit_gate import GATE_UPDATES, FixedRecall, GatedRecall
from src.adapters.minigrid_exit_recall import ExitRecall, sequences
from src.adapters.minigrid_exit_reflection import ReflectedRecall
from src.adapters.minigrid_exit_switchback import RouteRecall, split_route, switch_view
from src.adapters.minigrid_exit_shutter import _heading
from src.adapters.minigrid_exit_vision import ExitVision
from src.adapters.minigrid_junction_gate import JunctionRecall
from src.adapters.minigrid_late_exit import LateRecall
from src.adapters.minigrid_return_gru import ReturnGRU
from src.core.minigrid_key_door import MiniGridKeyDoorLayout
from src.shared.process_memory import ProcessRssSampler
from src.shared.torch_runtime import require_torch

SEEDS = routes.SEEDS
TRAIN = tuple((r, c) for r in bend.TRAIN + routes.TRAIN for c in CUES)
PROBES = routes.schedule(False, 0) + routes.schedule(True, 0)
SPLITS = ("alternating", "repeated", "left", "right", "coverage")
HEADS: dict[str, type[RouteRecall]] = {"original": RouteRecall, "reflection": ReflectedRecall}
CROSSED = ("cross_a", "cross_b")
FACTOR_HEADS: dict[str, type[RouteRecall]] = dict(
    reflection=ReflectedRecall, separated=FactorRecall, local=LocalRecall, aligned=AlignedRecall
)
AFTER_TURN: dict[str, type[RouteRecall]] = {"aligned": AlignedRecall, "late": LateRecall}
LATE_MODES = {"aligned": ("intact",), "late": ("intact", "pooled", "swapped", "forget")}
GATE_HEADS: dict[str, type[GatedRecall]] = {"learned": GatedRecall, "fixed": FixedRecall}
GATE_MODES = {"learned": ("intact", "early", "swapped", "forget"), "fixed": ("intact",)}
# #660 backbone digests in seed order. No probe data is loaded.
GATE_REFERENCE = "ad6cd62de485bf7b1cc7fb864479bd1f296fa2a603f942698c4da4bf97af18b5"
FACTOR_REPORT = 48 * 1024**2
MAX_SECONDS = 1200
MAX_REPORT = 32 * 1024**2
Models = dict[str, dict[int, RouteRecall]]


def included(room: MiniGridKeyDoorLayout, split: str) -> bool:
    """Select TRAIN examples only. Probe novelty depends on the full turn string."""
    if split in ("alternating", "repeated"):
        return fold(room) == split
    if split in ("left", "right"):
        return pattern(room)[0] == split[0].upper()
    if split in CROSSED:
        # Each partition sees left and right, far and near, and both signs of
        # lateral displacement. Every complete order stays in just one set.
        a = pattern(room) in ("LRL", "LRR", "RRL")
        return a if split == "cross_a" else not a
    if split == "coverage":
        # Both cues in each of eight route cells, with key order counterbalanced.
        return room.swap_keys == (
            (pattern(room)[0] == "R") ^ (fold(room) == "alternating") ^ bool(room.switch_side)
        )
    raise ValueError("unknown training partition")


def selected(split: str) -> tuple[int, ...]:
    return tuple(i for i, (room, _) in enumerate(TRAIN) if included(room, split))


def seen(split: str) -> frozenset[str]:
    return frozenset(pattern(TRAIN[i][0]) for i in selected(split))


def modes_for(split: str, name: str, *, factors: bool) -> tuple[str, ...]:
    if factors:
        controls = name == "aligned" and split in ("alternating", "repeated", *CROSSED)
    else:
        controls = name == "reflection" and split != "coverage"
    return ("intact", "pooled", "swapped") if controls else ("intact",)


def describe(
    *,
    factors: bool = False,
    lengths: bool = False,
    lateral: bool = False,
    after_turn: bool = False,
    learn_gate: bool = False,
    cycle_keys: bool = False,
    exit_delay: bool = False,
    forward: bool = False,
    distractors: bool = False,
    balanced: bool = False,
    combined: bool = False,
    post_pickup: bool = False,
    junction: bool = False,
    two_decoys: bool = False,
) -> Row:
    options = (
        factors,
        lengths,
        lateral,
        after_turn,
        learn_gate,
        cycle_keys,
        exit_delay,
        forward,
        distractors,
        balanced,
        combined,
        post_pickup,
        junction,
        two_decoys,
    )
    if sum(options) > 1:
        raise ValueError("choose one transfer protocol")
    if junction or two_decoys:
        return composite.junction_protocol(
            describe(post_pickup=True), PROBES, two_decoys=two_decoys
        )
    if combined or post_pickup:
        return composite.protocol(describe(balanced=True), post_pickup=post_pickup)
    if balanced:
        return movement.balanced_protocol(describe(distractors=True))
    if forward or distractors:
        return movement.protocol(describe(exit_delay=True), PROBES, distractors=distractors)
    if exit_delay:
        return delays.protocol(describe(cycle_keys=True))
    if cycle_keys:
        protocol = describe(learn_gate=True)
        protocol.update(
            study="R4.2-666",
            heads=tuple(keys.HEADS),
            interventions=keys.MODES,
            camera="original 7x7 only, two learned gates, TRAIN-only key cycling",
            control_reference=keys.CONTROL,
            narrow_interventions=keys.MODES,
        )
        # Same five wide conditions as #663 by count. Also intervene on
        # the narrow approaches where acquisition previously failed.
        if sum(map(len, keys.MODES.values())) != 5:
            raise ValueError("unexpected key schedule")
        limits = protocol["limits"]
        extra = 24 * 3 * len(PROBES)
        limits["resets"] += extra
        limits["steps"] += extra * 16
        limits["report_bytes"] = FACTOR_REPORT
        return protocol
    if learn_gate:
        protocol = describe(after_turn=True)
        protocol.update(
            study="R4.2-663",
            heads=tuple(GATE_HEADS),
            interventions=GATE_MODES,
            camera="original 7x7 only, learned wait/left/right vs fixed timing",
            reference=GATE_REFERENCE,
            gate_updates_per_fit=GATE_UPDATES,
        )
        if sum(map(len, GATE_MODES.values())) != len(corridors.LATERAL):
            raise ValueError("unexpected acquisition schedule")
        protocol["limits"]["updates"] += 48 * GATE_UPDATES
        return protocol
    if after_turn:
        protocol = describe(lateral=True)
        protocol.update(
            study="R4.2-660",
            heads=tuple(AFTER_TURN),
            interventions=LATE_MODES,
            camera="original 7x7 only, late head receives one post-turn glimpse",
        )
        # Five lateral conditions as in #657. Also replay the short crossing
        # controls on the new head and charge its TRAIN updates.
        if sum(map(len, LATE_MODES.values())) != len(corridors.LATERAL):
            raise ValueError("unexpected post-turn schedule")
        limits = protocol["limits"]
        limits["resets"] += 24 * len(PROBES)
        limits["steps"] += 24 * len(PROBES) * 16
        limits["updates"] += 24 * UPDATES
        return protocol
    if lengths or lateral:
        protocol = describe()
        protocol.update(
            study="R4.2-657" if lateral else "R4.2-654",
            partitions={s: protocol["partitions"][s] for s in corridors.SPLITS},
            heads=("aligned",),
            reference=corridors.REFERENCE,
            lengths=corridors.describe(lateral=lateral),
            interventions=corridors.LATERAL
            if lateral
            else "intact replay, then intact, pooled and swapped at each new length",
        )
        # Each of 24 frozen policies replays 64 original probes before the new rooms.
        modes = len(corridors.LATERAL if lateral else corridors.MODES)
        batch = corridors.batches(lateral=lateral)
        episodes = sum(len(b) for b in batch.values())
        steps = sum(room.action_limit for b in batch.values() for _, room, _ in b)
        protocol["limits"].update(
            resets=72 + 24 * (64 + modes * episodes),
            steps=72 * 16 + 24 * (64 * 16 + modes * steps),
            steps_per_episode=max(room.action_limit for b in batch.values() for _, room, _ in b),
            updates=13824,
        )
        return protocol
    splits = SPLITS + CROSSED if factors else SPLITS
    heads = FACTOR_HEADS if factors else HEADS
    return dict(
        study="R4.2-651" if factors else "R4.2-648",
        backbone="anchored #638 only",
        seeds=dict(model=SEEDS, train=17, probe_test=23),
        train=[(r.context, c, pattern(r)) for r, c in TRAIN],
        probes=[(r.context, c, pattern(r)) for _, r, c in PROBES],
        partitions={s: dict(indices=selected(s), seen=sorted(seen(s))) for s in splits},
        heads=tuple(heads),
        interventions=(
            "aligned on alternating, repeated and both crossed splits: pooled, swapped"
            if factors
            else "reflection except coverage: pooled, swapped"
        ),
        limits=dict(
            resets=27720 if factors else 13896,
            steps=443520 if factors else 222336,
            steps_per_episode=16,
            updates=73728 if factors else 32256,
            seconds=MAX_SECONDS,
            rss_bytes=base.MAX_RSS,
            report_bytes=FACTOR_REPORT if factors else MAX_REPORT,
        ),
    )


def _feature_coverage(batch: tuple[base.Trace, ...]) -> Row:
    """Check the actual sensed TRAIN signals before fitting, without probe data."""
    torch = require_torch()
    signals = []
    for trace in batch:
        initial = _heading(trace[0][0][-1])
        bits = [split_route(bend_view(obs), initial)[1] for obs, _, _ in trace]
        active = [b for b in bits if any(b)]
        if len(active) != 1 or sum(active[0]) != 1:
            raise ValueError("expected one unambiguous TRAIN glimpse")
        signals.append(active[0])
    data = torch.tensor(signals, dtype=torch.float32, device="cpu")
    values = components(data)
    return dict(channels=data.sum(0).tolist(), ranges=[sorted(set(v)) for v in values.T.tolist()])


def _collect(
    single: base.Study,
    double: base.Study,
    splits: tuple[str, ...],
    *,
    raw: list[base.Trace] | None = None,
    raw_only: bool = False,
) -> dict[str, tuple[base.Trace, ...]]:
    traces = []
    for room, cue in TRAIN:
        study = double if room.switch_side else single
        trace = study.play(room, cue, "teacher", room.geometry)
        if raw is not None:
            raw.append(trace)
        if room.switch_side and not raw_only:
            trace = tuple((switch_view(obs), a, r) for obs, a, r in trace)
        traces.append(trace)
    for study in (single, double):
        balance._check_work(study, 16, training=True)
    groups = split_demos(tuple(traces))
    batches = {s: tuple(traces[i] for i in selected(s)) for s in splits}
    if any(len(batch) != 16 for batch in batches.values()) or any(
        batches[s] != v for s, v in groups.items()
    ):
        raise ValueError("unexpected TRAIN selection")
    return batches


def _fit(
    train: base.Study,
    shifted: base.Study,
    cap: base.Study,
    report: Row,
    policies: dict[int, ReturnGRU],
    rich: dict[int, ExitVision],
    backbones: dict[int, ExitRecall],
    batches: dict[str, tuple[base.Trace, ...]],
    models: Models,
    heads: dict[str, type[RouteRecall]],
    raw: list[base.Trace],
) -> None:
    # Do not call #644's full-data route fit. The common policy has only seen
    # straight approaches, with at most two navigation turns after realigning.
    data = prior._fit_vision(train, shifted, report, policies, rich, seeds=SEEDS)
    extra = geometry._demonstrate(cap)
    for row in train.rows + shifted.rows + cap.rows:
        a = row["actions"]
        if 3 not in a or sum(t in (0, 1) for t in a[a.index(3) + 2 :]) > 2:
            raise ValueError("unexpected bend sequence in backbone")
    expanded = sequences(data, train.guard) + sequences(extra, train.guard)
    for seed, visual in rich.items():
        backbone = backbones[seed] = ExitRecall(visual, seed=seed, anchored=True)
        fit = backbone.fit(expanded, train.guard, augmented=True)
        if fit["examples"] != 2814 or visual.digest() != report["rich"][seed]["weights"]:
            raise ValueError("unexpected backbone fit")
        frozen = backbone.digest()
        report["backbone"][seed] = dict(fit, weights=frozen)
        initial: dict[tuple[int, int], str] = {}
        for split, batch in batches.items():
            for name, head in heads.items():
                train.guard()
                arm = f"{split}_{name}"
                model = models[arm][seed] = head(backbone, seed=seed)
                shape = (model.write.in_features, model.contexts)
                digest = model.digest()
                if initial.setdefault(shape, digest) != digest:
                    raise ValueError("unmatched initial weights at equal dimensions")
                # The earlier switchback shutter destroys later observations.
                # Reuse exactly the same TRAIN steps before that transformation.
                demos = tuple(raw[i] for i in selected(split)) if name == "late" else batch
                result = model.fit_bends(demos, train.guard)
                if (
                    result["examples"] != 240
                    or model.bend_updates != UPDATES
                    or model.bend_attempted != UPDATES
                    or ExitRecall.digest(model) != frozen
                    or backbone.digest() != frozen
                ):
                    raise ValueError("mismatched route fit or backbone drift")
                receipt = dict(result, weights=model.digest())
                if isinstance(model, GatedRecall):
                    if model.gate_updates != GATE_UPDATES or model.gate_attempted != GATE_UPDATES:
                        raise ValueError("unexpected gate fit")
                    receipt.update(
                        gate_weights=model.gate_digest(), route_weights=LateRecall.digest(model)
                    )
                report["fits"].setdefault(arm, {})[seed] = receipt


def _verify_gates(report: Row, *, cycle_keys: bool = False, forward: bool = False) -> None:
    hashes = "".join(report["backbone"][i]["weights"] for i in SEEDS)
    report["reconstructed"] = sha256(hashes.encode("ascii")).hexdigest()
    if report["reconstructed"] != GATE_REFERENCE:
        raise ValueError("backbones differ from #660")
    fields: tuple[str, ...] = ("parameters", "examples", "gate_examples", "gate_updates", "updates")
    if forward and "junction" in report["protocol"]["heads"]:
        composite.verify_balanced(report)
    elif forward and "distractor" in report["protocol"]["heads"]:
        movement.verify_control(report)
    elif forward:
        delays.verify_weights(report)
    elif cycle_keys:
        keys.verify_control(report)
    else:
        fields += ("gate_weights",)
    heads = report["protocol"]["heads"]
    for split in corridors.SPLITS:
        for seed in SEEDS:
            control, candidate = (report["fits"][f"{split}_{name}"][seed] for name in heads)
            for field in fields:
                if control[field] != candidate[field]:
                    raise ValueError(f"unmatched acquisition fit: {field}")


def _failure(row: Row, double: bool) -> str:
    if not row["correct_on_time"]:
        return "cue_or_timing"
    if not row["held_key"] or not row["realigned"]:
        return "pickup_or_realignment"
    if not row["turned"]:
        return "first_corner"
    if double and not row["second"]:
        return "second_corner"
    if not row["reached"]:
        return "approach"
    if not row["correct"]:
        return "exit_choice"
    return "success" if row["total_return"] > 0 else "after_choice"


def _summarize(rows: list[Row], probes: corridors.Schedule = PROBES) -> Row:
    families = matched._scores(rows, probes)
    results: Row = dict(families=families)
    for label in ("familiar", "held"):
        batch = [r for r in rows if r["novelty"] == label]
        results[label] = dict(
            episodes=len(batch),
            stages=dict(Counter(r["outcome"] for r in batch)),
            reached=sum(r["reached"] for r in batch),
            correct=sum(r["correct"] for r in batch),
            total_return=sum(r["total_return"] for r in batch),
        )
    pairs = [(r, rows[i + 4]) for i, r in enumerate(rows) if i % 8 < 4]
    results["pairs"] = dict(
        total=len(pairs),
        reached=sum(a["reached"] and b["reached"] for a, b in pairs),
        both_solved=sum(a["total_return"] > 0 and b["total_return"] > 0 for a, b in pairs),
    )
    return results


def _probe(
    train: base.Study,
    report: Row,
    split: str,
    name: str,
    seed: int,
    model: RouteRecall,
    *,
    factors: bool,
    lengths: bool = False,
    lateral: bool = False,
    after_turn: bool = False,
    learn_gate: bool = False,
    cycle_keys: bool = False,
    exit_delay: bool = False,
    forward: bool = False,
    combined: bool = False,
) -> None:
    arm = f"{split}_{name}"
    known = seen(split)
    narrow_modes = keys.MODES[name] if cycle_keys else modes_for(split, name, factors=factors)
    schedule = [(mode, mode, "original", PROBES) for mode in narrow_modes]
    if lengths:
        schedule.extend(
            (f"{group}_{mode}", mode, "original", batch)
            for group, batch in corridors.batches().items()
            for mode in corridors.MODES
        )
    if lateral:
        schedule.extend(
            (f"{group}_{glimpse}_{mode}", mode, glimpse, batch)
            for group, batch in corridors.batches(lateral=True).items()
            for glimpse, mode in corridors.LATERAL
        )
    distractors = forward and "distractor" in report["protocol"]["heads"]
    if forward:
        if "junction" in report["protocol"]["heads"]:
            trials = composite.junction_batches(
                PROBES, two_decoys=report["protocol"]["study"] == composite.TWO_DECOYS
            )
        elif combined:
            trials = composite.batches(
                post_pickup=report["protocol"]["study"] == composite.POST_PICKUP
            )
        else:
            trials = movement.batches(PROBES, distractors=distractors)
        schedule = [
            (f"{group}_{mode}", mode, "original", batch)
            for group, batch in trials.items()
            for mode in report["protocol"]["modes"][name][group]
        ]
    elif exit_delay:
        schedule = [
            (f"{group}_{mode}", mode, "original", batch)
            for group, batch in delays.batches().items()
            for mode in delays.MODES[name]
        ]
    elif after_turn or learn_gate or cycle_keys:
        interventions = report["protocol"]["interventions"]
        schedule.extend(
            (f"{group}_original_{mode}", mode, "original", batch)
            for group, batch in corridors.batches(lateral=True).items()
            for mode in interventions[name]
        )
    for key, mode, glimpse, batch in schedule:
        study = base.Study(train.guard)
        study.stages.extend(train.stages)
        record: Row = dict(episodes=study.rows)
        report["probes"].setdefault(arm, {}).setdefault(seed, {})[key] = record
        try:
            for group, room, cue in batch:
                camera = routes.Camera(model, bool(room.switch_side), mode)
                trace = study.play(room, cue, "recurrent", group, camera, glimpse=glimpse)
                row = study.rows[-1]
                routes._audit(trace, row, room, camera)
                if combined and not key.startswith("narrow_"):
                    composite.audit(trace, row, room)
                elif exit_delay or (forward and movement.is_return(group)):
                    delays.audit(trace, row, room)
                elif distractors and movement.is_crossing(group):
                    movement.audit_crossing(trace, row)
                elif cycle_keys and key == "intact":
                    if not isinstance(model, GatedRecall) or model.fixed:
                        raise ValueError("key replay requires learned acquisition")
                    keys.audit_keys(trace, row, model)
                order = pattern(room)
                row.update(
                    order=order,
                    novelty="familiar" if order in known else "held",
                    outcome=_failure(row, bool(room.switch_side)),
                )
        finally:
            record["work"] = asdict(study.work)
        # Per-room caps are enforced before each native step. Reconcile exact
        # action counts here as well, including episodes ending before timeout.
        work = study.work
        steps = sum(len(r["actions"]) for r in study.rows)
        if not (
            work.resets_attempted == work.resets_returned == work.closes_confirmed == len(batch)
            and work.steps_attempted == work.steps_returned == work.policy_calls == steps
            and work.teacher_calls == 0
            and all(
                0 < len(row["actions"]) <= room.action_limit
                for row, (_, room, _) in zip(study.rows, batch, strict=True)
            )
        ):
            raise ValueError("incomplete native probe work")
        if (
            model.digest() != report["fits"][arm][seed]["weights"]
            or model.bend_updates != UPDATES
            or model.bend_attempted != UPDATES
        ):
            raise ValueError("probe changed frozen policy")
        report["scores"].setdefault(arm, {}).setdefault(seed, {})[key] = _summarize(
            study.rows, batch
        )


def run(
    *,
    factors: bool = False,
    lengths: bool = False,
    lateral: bool = False,
    after_turn: bool = False,
    learn_gate: bool = False,
    cycle_keys: bool = False,
    exit_delay: bool = False,
    forward: bool = False,
    distractors: bool = False,
    balanced: bool = False,
    combined: bool = False,
    post_pickup: bool = False,
    junction: bool = False,
    two_decoys: bool = False,
) -> Row:
    protocol = describe(
        factors=factors,
        lengths=lengths,
        lateral=lateral,
        after_turn=after_turn,
        learn_gate=learn_gate,
        cycle_keys=cycle_keys,
        exit_delay=exit_delay,
        forward=forward,
        distractors=distractors,
        balanced=balanced,
        combined=combined,
        post_pickup=post_pickup,
        junction=junction,
        two_decoys=two_decoys,
    )
    junction = junction or two_decoys
    combined = combined or post_pickup or junction
    forward = forward or distractors or balanced or combined
    key_fits = cycle_keys or exit_delay or forward
    seconds = protocol["limits"]["seconds"]
    splits = tuple(protocol["partitions"])
    available = {
        **HEADS,
        **FACTOR_HEADS,
        **AFTER_TURN,
        **GATE_HEADS,
        **keys.HEADS,
        **movement.HEADS,
        **movement.DISTRACTOR_HEADS,
        **movement.BALANCED_HEADS,
        "junction": JunctionRecall,
    }
    heads = {name: available[name] for name in protocol["heads"]}
    started = monotonic()
    memory = ProcessRssSampler(interval_seconds=0.01)

    def guard() -> None:
        if (
            memory.sample() is None
            or memory.peak_bytes is None
            or memory.peak_bytes > base.MAX_RSS
            or monotonic() - started >= seconds
        ):
            raise RuntimeError("transfer resources exceeded or RSS unavailable")

    train, shifted, cap = base.Study(guard), base.Study(guard), base.Study(guard)
    single = base.Study(guard, teacher_factory=bend.BendTeacher)
    double = base.Study(guard, teacher_factory=routes.SwitchTeacher)
    policies: dict[int, ReturnGRU] = {}
    rich: dict[int, ExitVision] = {}
    backbones: dict[int, ExitRecall] = {}
    models: Models = {f"{s}_{n}": {} for s in splits for n in heads}
    report: Row = dict(
        status="incomplete",
        protocol=protocol,
        training=train.rows,
        stages=train.stages,
        shifted=shifted.rows,
        cap=cap.rows,
        single=single.rows,
        double=double.rows,
        rich={},
        backbone={},
        fits={},
        probes={},
        scores={},
    )
    try:
        with memory:
            guard()
            if require_torch().get_num_threads() != 1:
                raise RuntimeError("expected one CPU thread")
            expected = 28 if factors else 10
            if lengths or lateral:
                expected = 2
            if after_turn or learn_gate or key_fits:
                expected = 4
            if (len(SEEDS), len(models), len(TRAIN), len(PROBES)) != (12, expected, 32, 64):
                raise ValueError("unexpected schedule")
            raw: list[base.Trace] = []
            batches = _collect(
                single,
                double,
                splits,
                raw=raw if after_turn else None,
                raw_only=learn_gate or key_fits,
            )
            if factors:
                coverage = {key: _feature_coverage(batch) for key, batch in batches.items()}
                report["feature_coverage"] = coverage
                if any(coverage[s]["ranges"] != coverage["coverage"]["ranges"] for s in CROSSED):
                    raise ValueError("missing component in crossed TRAIN data")
            _fit(
                train, shifted, cap, report, policies, rich, backbones, batches, models, heads, raw
            )
            if learn_gate or key_fits:
                _verify_gates(report, cycle_keys=key_fits, forward=forward)
            if combined and not junction:
                composite.verify_balanced(report)
            if exit_delay:
                delays.verify_weights(report)
            if lengths or lateral or after_turn:
                corridors.verify_weights(report)
            for split in splits:
                for name in heads:
                    for seed in SEEDS:
                        _probe(
                            train,
                            report,
                            split,
                            name,
                            seed,
                            models[f"{split}_{name}"][seed],
                            factors=factors,
                            lengths=lengths,
                            lateral=lateral,
                            after_turn=after_turn,
                            learn_gate=learn_gate,
                            cycle_keys=cycle_keys,
                            exit_delay=exit_delay,
                            forward=forward,
                            combined=combined,
                        )
            guard()
        guard()
        report["status"] = "complete"
    except Exception as exc:
        report["reason"] = f"{type(exc).__name__}: {exc}"[:512]
    report.update(
        training_work=[asdict(t.work) for t in (train, shifted, cap, single, double)],
        base_work=prior._work(policies),
        rich_work=prior._work(rich),
        repair_work=prior._work(backbones),
        route_work={
            arm: dict(
                updates=sum(m.bend_updates for m in cohort.values()),
                attempted=sum(m.bend_attempted for m in cohort.values()),
            )
            for arm, cohort in models.items()
        },
        process_rss=asdict(memory.snapshot()) if memory.peak_bytes is not None else None,
        elapsed_seconds=monotonic() - started,
    )
    if learn_gate or key_fits:
        report["gate_work"] = {
            arm: dict(
                updates=sum(m.gate_updates for m in cohort.values() if isinstance(m, GatedRecall)),
                attempted=sum(
                    m.gate_attempted for m in cohort.values() if isinstance(m, GatedRecall)
                ),
            )
            for arm, cohort in models.items()
        }
    if report["elapsed_seconds"] >= seconds:
        report.update(status="incomplete", reason="terminal time budget exceeded")
    if report["status"] != "complete":
        report.pop("scores")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--describe", action="store_true")
    mode.add_argument("--output", type=Path)
    study = parser.add_mutually_exclusive_group()
    study.add_argument("--factors", action="store_true", help="Run the #651 feature comparison")
    study.add_argument("--lengths", action="store_true", help="Run the #654 length probes")
    study.add_argument("--lateral", action="store_true", help="Run the #657 lateral probes")
    study.add_argument(
        "--after-turn", action="store_true", help="Run #660 with the original camera"
    )
    study.add_argument(
        "--learn-gate", action="store_true", help="Run #663 with matched gate capacity"
    )
    study.add_argument(
        "--cycle-keys", action="store_true", help="Run #666 key invariance comparison"
    )
    study.add_argument("--exit-delay", action="store_true", help="Run #669 frozen delayed returns")
    study.add_argument("--forward", action="store_true", help="Run #672 forward acquisition")
    study.add_argument("--distractors", action="store_true", help="Run #675 early door comparison")
    study.add_argument("--balanced", action="store_true", help="Run #677 balanced training")
    study.add_argument(
        "--combined", action="store_true", help="Run #680 combined distractors and delayed exits"
    )
    study.add_argument(
        "--post-pickup", action="store_true", help="Run #683 with lateral decoys after pickup"
    )
    study.add_argument(
        "--junction", action="store_true", help="Run #692 with learned junction evidence"
    )
    study.add_argument(
        "--two-decoys", action="store_true", help="Run #702 with early and crossing locks"
    )
    args = parser.parse_args(argv)
    if args.describe:
        print(
            json.dumps(
                describe(
                    factors=args.factors,
                    lengths=args.lengths,
                    lateral=args.lateral,
                    after_turn=args.after_turn,
                    learn_gate=args.learn_gate,
                    cycle_keys=args.cycle_keys,
                    exit_delay=args.exit_delay,
                    forward=args.forward,
                    distractors=args.distractors,
                    balanced=args.balanced,
                    combined=args.combined,
                    post_pickup=args.post_pickup,
                    junction=args.junction,
                    two_decoys=args.two_decoys,
                ),
                indent=2,
            )
        )
        return 0
    with args.output.open("x", encoding="utf8", newline="\n") as output:
        report = run(
            factors=args.factors,
            lengths=args.lengths,
            lateral=args.lateral,
            after_turn=args.after_turn,
            learn_gate=args.learn_gate,
            cycle_keys=args.cycle_keys,
            exit_delay=args.exit_delay,
            forward=args.forward,
            distractors=args.distractors,
            balanced=args.balanced,
            combined=args.combined,
            post_pickup=args.post_pickup,
            junction=args.junction,
            two_decoys=args.two_decoys,
        )
        body = json.dumps(report, allow_nan=False, separators=(",", ":")) + "\n"
        if len(body.encode()) > report["protocol"]["limits"]["report_bytes"]:
            raise ValueError("transfer report exceeds fixed output budget")
        output.write(body)
    print(json.dumps({"status": report["status"], "output": str(args.output)}))
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
