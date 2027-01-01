"""Prospective H8 comparisons with one fixed decoder per matched pair.

The passive description binds the literal schedules and source files. A paid
invocation requires the separately retained digest and a fresh destination.
Only TRAIN reaches the motor fit. The four pairs never share a score ranking.
"""

from argparse import ArgumentParser
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import sys
from threading import Lock
from time import perf_counter
from typing import Any, Callable

import numpy as np

from scripts.run_line_circuit_timescales import ALPHAS, TimescaleCircuit
from src.adapters import line_sensorimotor as line
from src.adapters.line_circuit_delay_control import MatchedDelayCircuit
from src.adapters.line_circuit_homeostasis import ActivityCircuit
from src.adapters.line_circuit_signs import SignCircuit
from src.core.coupled_energy import Array
from src.shared.process_memory import ProcessRssSampler, read_process_rss_bytes

TRAIN = ((0, -2, 9), (0, -2, 10), (0, 2, 9), (0, 2, 10))
DELAYS = (7, 11, 15)
DEV = tuple((x, g, d) for d in DELAYS for x in (-1, 1) for g in (-2, 2))
PAIRS = {
    "placement": ("source", "destination"),
    "forward_age": ("age_two", "age_one"),
    "gain": ("feedback", "shadow"),
    "rate_location": ("slow_cue_units", "slow_other_units"),
}
HEADS = {**PAIRS, "uniform": ("uniform",), "no_recurrence": ("no_recurrence",)}
ARMS = tuple(name for members in HEADS.values() for name in members)
CONSTRUCTION = ("shared_wiring", *ARMS)
MAX_BYTES = 1024**2
THREADS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
SOURCES = (
    "scripts/run_line_circuit_ablation.py",
    "scripts/run_line_circuit_timescales.py",
    "src/adapters/line_sensorimotor.py",
    "src/adapters/line_circuit_signs.py",
    "src/adapters/line_circuit_homeostasis.py",
    "src/adapters/line_circuit_delay.py",
    "src/adapters/line_circuit_delay_control.py",
    "src/core/line_navigation.py",
    "src/core/coupled_energy.py",
    "src/shared/process_memory.py",
    "scripts/__init__.py",
    "src/__init__.py",
    "src/adapters/__init__.py",
    "src/core/__init__.py",
    "src/shared/__init__.py",
)
REPORT = dict[str, Any]
Check = Callable[[], None]


def _encode(data: REPORT) -> bytes:
    return json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("ascii")


def _loaded_sources(*, require_uncached: bool) -> dict[str, str]:
    """Bind each imported project module to its expected local source file."""
    root = Path(__file__).resolve().parents[1]
    hashes = {}
    for relative in SOURCES:
        module = relative.removesuffix(".py").removesuffix("/__init__").replace("/", ".")
        loaded = sys.modules[__name__ if relative == SOURCES[0] else module]
        path = root / relative
        origin = getattr(loaded, "__file__", None)
        cached = getattr(loaded, "__cached__", None)
        if (
            not origin
            or Path(origin).resolve(strict=True) != path
            or path.resolve(strict=True) != path
            or (require_uncached and cached and Path(cached).exists())
        ):
            raise ValueError(f"foreign source or populated bytecode cache for {relative}")
        hashes[relative] = sha256(path.read_bytes()).hexdigest()
    return hashes


# A fresh interpreter reads the same files again before any work is admitted.
# Recomputing a new digest from edited files cannot rebind an old imported runner.
_IMPORTED = _loaded_sources(require_uncached=False)


def describe() -> REPORT:
    """Hash checked-out source bytes without constructing arms or advancing an environment."""
    if not sys.dont_write_bytecode or not sys.pycache_prefix:
        raise ValueError("use -B and a fresh -X pycache_prefix for this interpreter")
    current = _loaded_sources(require_uncached=True)
    if current != _IMPORTED:
        raise ValueError("source differs from the original import interval")
    if (line.SEED, line.RIDGE, line.LIMIT, line.WALL, line.RSS) != (28, 0.01, 6, 20, 256 * 1024**2):
        raise ValueError("original circuit constants changed")
    protocol = dict(
        protocol_id="line_h8_prospective_ledger_v3",
        role="synthetic_development_only",
        source_sha256=current,
        python=sys.version,
        numpy=np.__version__,
        train=TRAIN,
        development=DEV,
        seed=line.SEED,
        ridge=line.RIDGE,
        ridge_per_mean_row=dict(paired=line.RIDGE / 16, reference=line.RIDGE / 8),
        groups=HEADS,
        paired_first_minus_second=PAIRS,
        rates=ALPHAS,
        arm_order=ARMS,
        ticks="one cue, d further observations before first movement, then k-1 real returns",
        motor="equal pooled TRAIN features per arm, one unpenalized bias, fixed before development",
        primary="paired goals: first only / second only / both / neither",
        negative_control="no_recurrence equal first score at each opposite-goal start/delay",
        caps=dict(
            wall_seconds=line.WALL,
            sampled_peak_rss_bytes=line.RSS,
            report_bytes=MAX_BYTES,
            threads=THREADS,
            max_actions=line.LIMIT,
            teacher_steps=8,
            training_ticks=460,
            label_exposures=80,
            motor_solves=6,
            development_cases=120,
            development_steps=720,
            development_ticks=2040,
            total_ticks=2500,
            resets=160,
            shared_wiring_calls=1,
            arm_constructors=10,
            wiring_receipts=10,
        ),
    )
    return dict(protocol=protocol, sha256=sha256(_encode(protocol)).hexdigest())


def _request_build(report: REPORT, name: str) -> REPORT:
    """Retain the exact request even if resource admission or construction fails."""
    report["phase"] = "construct:" + name
    ledger = report["construction"]
    index = len(ledger)
    entry: REPORT = dict(component=name, attempted=False, returned=False)
    ledger.append(entry)
    if index >= len(CONSTRUCTION) or name != CONSTRUCTION[index]:
        raise ValueError("unexpected or duplicate H8 constructor")
    if index and ledger[index - 1]["returned"] is not True:
        raise ValueError("previous H8 constructor outstanding")
    return entry


def _audit_construction(report: REPORT) -> None:
    ledger = report["construction"]
    if len(ledger) != len(CONSTRUCTION) or any(
        row["component"] != name or row["attempted"] is not True or row["returned"] is not True
        for row, name in zip(ledger, CONSTRUCTION, strict=True)
    ):
        raise ValueError("incomplete or reordered H8 construction ledger")


def _build_arm(
    name: str, sensory: Array, matrices: dict[str, Array], command: Array
) -> line.Circuit:
    if name == "source":
        return SignCircuit("source")
    if name == "destination":
        return SignCircuit("destination")
    if name == "age_two":
        return MatchedDelayCircuit(2)
    if name == "age_one":
        return MatchedDelayCircuit(1)
    if name == "feedback":
        return ActivityCircuit("feedback")
    if name == "shadow":
        return ActivityCircuit("shadow")
    if name in ("slow_cue_units", "slow_other_units", "uniform"):
        stats = dict(integration_attempts=0, integration_returns=0, maximum_absolute_state=0.0)
        return TimescaleCircuit(sensory, matrices["structured"], command, ALPHAS[name], stats)
    if name == "no_recurrence":
        return line.FixedCircuit(sensory, matrices["no_recurrence"], command)
    raise ValueError("unknown H8 constructor")


def _circuits(report: REPORT, guard: Check) -> dict[str, line.Circuit]:
    request = _request_build(report, "shared_wiring")
    guard()
    request["attempted"] = True
    wiring = line._wiring()
    request["returned"] = True
    result: dict[str, line.Circuit] = {}
    for name in ARMS:
        request = _request_build(report, name)
        guard()
        request["attempted"] = True
        circuit = _build_arm(name, *wiring)
        request["returned"] = True
        result[name] = circuit
    _audit_construction(report)
    return result


def _stats() -> REPORT:
    return dict(
        training_requests=0,
        training_attempts=0,
        training_returns=0,
        development_requests=0,
        development_attempts=0,
        development_returns=0,
        resets_requested=0,
        resets_attempted=0,
        resets_returned=0,
        receipts_requested=0,
        receipts_attempted=0,
        receipts_returned=0,
        labels_attempted=0,
        labels_returned=0,
        peak_absolute_state=0.0,
        peak_absolute_command=0.0,
        corrections_at_limit=0,
        minimum_gain=1.0,
        maximum_gain=1.0,
        development=[],
    )


@dataclass
class _Tracked:
    """Count each attempted tick and its actual return, including faulting paths."""

    circuit: line.Circuit
    stats: REPORT
    guard: Check
    phase: str = "training"

    def reset(self) -> Array:
        self.stats["resets_requested"] += 1
        if self.stats["resets_requested"] > 16:
            raise ValueError("per-arm reset allowance exhausted")
        self.guard()
        self.stats["resets_attempted"] += 1
        state = self.circuit.reset()
        self.stats["resets_returned"] += 1
        width = (
            16
            if isinstance(self.circuit, MatchedDelayCircuit)
            else 9
            if isinstance(self.circuit, ActivityCircuit)
            else 8
        )
        if state.dtype != np.float64 or state.shape != (width,) or state.any():
            raise ValueError("episode requires a fresh zero register")
        self.stats["state_bytes"] = state.nbytes
        return state

    def advance(self, observation: line.Observation, state: Array) -> tuple[Array, Array]:
        s = self.stats
        s[self.phase + "_requests"] += 1
        if s[self.phase + "_requests"] > (46 if self.phase == "training" else 204):
            raise ValueError("per-arm tick allowance exhausted")
        self.guard()
        s[self.phase + "_attempts"] += 1
        returned = self.circuit.advance(observation, state)
        s[self.phase + "_returns"] += 1
        updated, intent = returned
        if updated.shape != state.shape or intent.shape != (line.COMMANDS,):
            raise ValueError("unexpected state or command width")
        for vector, key in ((updated, "peak_absolute_state"), (intent, "peak_absolute_command")):
            peak = float(np.max(np.abs(vector)))
            if vector.dtype != np.float64 or not np.isfinite(peak) or peak > 1:
                raise ValueError("invalid or unbounded H8 transition")
            s[key] = max(s[key], peak)
        if isinstance(self.circuit, ActivityCircuit):
            stats = self.circuit.activity(state)
            gain = float(stats["next_gain"])
            s["minimum_gain"] = min(s["minimum_gain"], gain)
            s["maximum_gain"] = max(s["maximum_gain"], gain)
            s["corrections_at_limit"] += int(stats["at_limit"])
        return updated, intent

    def receipt(self, weights: Array) -> REPORT:
        self.stats["receipts_requested"] += 1
        if self.stats["receipts_requested"] > 1:
            raise ValueError("per-arm receipt allowance exhausted")
        self.guard()
        self.stats["receipts_attempted"] += 1
        result = self.circuit.receipt(weights)
        self.stats["receipts_returned"] += 1
        return result


def _declared_prefix(start: int, goal: int, delay: int) -> list[line.Observation]:
    """Independent cue specification for the history and trajectory audits."""
    position = {-1: -0.5, 0: 0.0, 1: 0.5}[start]
    cue = {-2: -1.0, 2: 1.0}[goal]
    return [(position, cue, 0.0)] + [(position, 0.0, 0.0)] * delay


def _teachers(report: REPORT, guard: Check) -> list[line.TeacherEpisode]:
    episodes = []
    for case in TRAIN:
        guard()
        entry: REPORT = dict(case=case)
        report["teacher"].append(entry)
        episode = line._teacher_episode(*case, report["work"])
        start, goal, delay = case
        prefix = _declared_prefix(start, goal, delay)
        label = int(goal > 0)
        next_public = (goal / 4, 0.0, goal / 4)
        expected = tuple((row, None) for row in prefix[:-1]) + (
            (prefix[-1], label),
            (next_public, label),
        )
        if episode != expected:
            raise ValueError("teacher history differs from the declared two-action trajectory")
        entry["rows"] = episode
        episodes.append(episode)
    return episodes


def _rows(arm: _Tracked, episodes: Sequence[line.TeacherEpisode]) -> list[list[float]]:
    features = []
    for episode in episodes:
        state = arm.reset()
        for public, action in episode:
            if action is not None:
                arm.stats["labels_attempted"] += 1
            state, intent = arm.advance(public, state)
            if action is not None:
                features.append([*intent, 1.0, float(2 * action - 1)])
                arm.stats["labels_returned"] += 1
    return features


def _solve(rows: list[list[float]]) -> Array:
    """One shared ridge system, preserving the reference unpenalized bias."""
    encoded = np.asarray(rows, dtype=np.float64)
    x, y = encoded[:, :-1], encoded[:, -1]
    penalty = np.diag([line.RIDGE] * line.COMMANDS + [0.0])
    return np.asarray(np.linalg.solve(x.T @ x + penalty, x.T @ y), dtype=np.float64)


def _fit_group(
    names: tuple[str, ...],
    arms: dict[str, _Tracked],
    episodes: Sequence[line.TeacherEpisode],
    entry: REPORT,
    work: dict[str, int],
    guard: Check,
) -> Array:
    rows = []
    for name in names:
        entry["encoding"] = name
        rows.extend(_rows(arms[name], episodes))
    if len(rows) != 8 * len(names):
        raise ValueError("TRAIN group lacks equal fixed exposure")
    guard()
    work["fit_rows_attempted"] += len(rows)
    work["fit_attempts"] += 1
    weights = _solve(rows)
    work["fits_returned"] += 1
    work["fit_rows_returned"] += len(rows)
    if (
        weights.shape != (line.COMMANDS + 1,)
        or weights.dtype != np.float64
        or not np.isfinite(weights).all()
    ):
        raise ValueError("invalid pooled readout")
    weights.setflags(write=False)
    entry.update(members=names, motor_weights=weights.tolist(), rows=len(rows))
    del entry["encoding"]
    for name in names:
        arms[name].stats["wiring"] = arms[name].receipt(weights)
        arms[name].phase = "development"
    return weights


def _check_path(trace: REPORT) -> None:
    """Audit public feedback and legal motion without spending a second simulator trajectory."""
    start, goal, delay = trace["case"]
    actions = trace["actions"]
    visible = _declared_prefix(start, goal, delay)
    if not 1 <= len(actions) <= line.LIMIT:
        raise ValueError("invalid episode length")
    position = start
    terminal = False
    forced = 0
    for index, row in enumerate(actions):
        score = row["score"]
        forced += int(abs(position) == 2)
        preferred = int(score > 0)
        chosen = 1 if position == -2 else 0 if position == 2 else preferred
        position += 2 * chosen - 1
        terminal = position == goal
        if (
            type(score) is not float
            or not isfinite(score)
            or type(row["preferred"]) is not int
            or type(row["action"]) is not int
            or row["preferred"] != preferred
            or row["action"] != chosen
            or row["position"] != position / 2
            or row["reward"] != float(terminal)
            or row["terminal"] is not terminal
            or (terminal and index + 1 != len(actions))
        ):
            raise ValueError("inconsistent closed-loop transition")
        if index + 1 < len(actions):
            visible.append((position / 2, 0.0, chosen - 0.5))
    if (
        visible != trace["public"]
        or trace["success"] is not terminal
        or trace["episode_return"] != float(terminal)
        or trace["termination"] != ("goal" if terminal else "action_limit")
        or (not terminal and len(actions) != line.LIMIT)
    ):
        raise ValueError("public trajectory or termination disagrees with actual motion")
    trace.update(
        first_wrong=actions[0]["action"] != int(goal > start),
        forced_decisions=forced,
        overrides=sum(row["preferred"] != row["action"] for row in actions),
        extra_steps=max(0, len(actions) - abs(goal - start)),
    )


def _summarize(name: str, traces: list[REPORT]) -> REPORT:
    if tuple(row["case"] for row in traces) != DEV:
        raise ValueError("development case omitted, duplicated or reordered")
    opposed = []
    for left, right in zip(traces[::2], traces[1::2], strict=True):
        difference = right["actions"][0]["score"] - left["actions"][0]["score"]
        if name == "no_recurrence" and difference != 0:
            raise ValueError("memoryless first choice leaked a delayed instruction")
        opposed.append(
            dict(
                start=left["case"][0],
                delay=left["case"][2],
                both_reached=left["success"] and right["success"],
                positive_minus_negative=difference,
            )
        )
    result = {}
    for delay in DELAYS:
        batch = [r for r in traces if r["case"][2] == delay]
        result[str(delay)] = dict(
            successes=sum(r["success"] for r in batch),
            timeouts=sum(r["termination"] == "action_limit" for r in batch),
            movements=sum(len(r["actions"]) for r in batch),
            wrong_first=sum(r["first_wrong"] for r in batch),
            forced=sum(r["forced_decisions"] for r in batch),
            extra_steps=sum(r["extra_steps"] for r in batch),
        )
    return dict(by_delay=result, opposed=opposed)


def _paired(left: list[REPORT], right: list[REPORT]) -> REPORT:
    counts = {"first_only": 0, "second_only": 0, "both": 0, "neither": 0}
    for a, b, case in zip(left, right, DEV, strict=True):
        if a["case"] != case or b["case"] != case:
            raise ValueError("unmatched factor comparison")
        if a["success"] and b["success"]:
            counts["both"] += 1
        elif a["success"]:
            counts["first_only"] += 1
        elif b["success"]:
            counts["second_only"] += 1
        else:
            counts["neither"] += 1
    return counts


def _new_report(pin: REPORT) -> REPORT:
    work = dict.fromkeys(
        (
            "teacher_steps_attempted",
            "teacher_steps_returned",
            "fit_attempts",
            "fits_returned",
            "fit_rows_attempted",
            "fit_rows_returned",
            "development_circuit_ticks",
            "development_steps_attempted",
            "development_steps_returned",
        ),
        0,
    )
    return dict(
        **pin,
        status="incomplete",
        phase="preflight",
        reason=None,
        work=work,
        construction=[],
        teacher=[],
        heads={},
        arms={name: _stats() for name in ARMS},
        comparisons={},
    )


def _evaluate(port: _Tracked, weights: Array, report: REPORT, guard: Check) -> None:
    work = report["work"]
    for case in DEV:
        guard()
        trace: REPORT = dict(case=case, termination="incomplete")
        port.stats["development"].append(trace)
        before = port.stats["development_attempts"]
        line._closed_loop(*case, port, weights, trace, work)
        _check_path(trace)
        if port.stats["development_attempts"] - before != len(trace["public"]):
            raise ValueError("paid trajectory differs from per-case public updates")


def _audit_work(report: REPORT) -> None:
    work = report["work"]
    if (
        len(report["teacher"]) != 4
        or len(report["heads"]) != 6
        or tuple(report["arms"]) != ARMS
        or work["teacher_steps_attempted"] != 8
        or work["teacher_steps_returned"] != 8
        or work["fit_attempts"] != 6
        or work["fits_returned"] != 6
        or work["fit_rows_attempted"] != 80
        or work["fit_rows_returned"] != 80
    ):
        raise ValueError("shared teacher or readout work differs from protocol")
    ticks, moves = 0, 0
    for stats in report["arms"].values():
        episodes = stats["development"]
        actions = sum(len(row["actions"]) for row in episodes)
        updates = actions + sum(case[2] for case in DEV)
        if (
            len(episodes) != 12
            or actions > 72
            or updates > 204
            or stats["training_requests"] != 46
            or stats["development_requests"] != updates
            or stats["resets_requested"] != 16
            or stats["receipts_requested"] != 1
            or stats["receipts_attempted"] != 1
            or stats["receipts_returned"] != 1
            or stats["training_attempts"] != 46
            or stats["training_returns"] != 46
            or stats["labels_attempted"] != 8
            or stats["labels_returned"] != 8
            or stats["development_attempts"] != updates
            or stats["development_returns"] != updates
            or stats["resets_attempted"] != 16
            or stats["resets_returned"] != 16
        ):
            raise ValueError("unbalanced arm work or per-case episode charges")
        moves += actions
        ticks += updates
    if (
        work["development_steps_attempted"] != moves
        or work["development_steps_returned"] != moves
        or work["development_circuit_ticks"] != ticks
        or moves > 720
        or ticks > 2040
    ):
        raise ValueError("assessment actions or circuit totals do not reconcile")


def _execute(report: REPORT, guard: Check) -> None:
    report["phase"] = "teacher"
    episodes = _teachers(report, guard)
    ports = {
        name: _Tracked(circuit, report["arms"][name], guard)
        for name, circuit in _circuits(report, guard).items()
    }
    if tuple(ports) != ARMS or len({id(p.circuit) for p in ports.values()}) != len(ARMS):
        raise ValueError("fixed H8 order or inventory changed")
    heads: dict[str, Array] = {}
    for group, members in HEADS.items():
        report["phase"] = "train:" + group
        entry: REPORT = dict(members=members)
        report["heads"][group] = entry
        weights = _fit_group(members, ports, episodes, entry, report["work"], guard)
        heads.update(dict.fromkeys(members, weights))
    for name in ARMS:
        report["phase"] = "development:" + name
        _evaluate(ports[name], heads[name], report, guard)
    report["phase"] = "audit"


def _aggregate(report: REPORT) -> None:
    _audit_work(report)
    for name, item in report["arms"].items():
        item["summary"] = _summarize(name, item["development"])
    for factor, (first, second) in PAIRS.items():
        report["comparisons"][factor] = _paired(
            report["arms"][first]["development"], report["arms"][second]["development"]
        )


def _reading(value: int | None) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError("current process RSS unavailable")
    if value > line.RSS:
        raise ValueError("current process RSS exceeded")
    return value


def _live_rss() -> int:
    return _reading(read_process_rss_bytes())


@dataclass
class _RssFault:
    """Preserve the first rejected observation even when subsequent readings recover."""

    reason: str | None = None

    def remember(self, error: Exception) -> None:
        if self.reason is None:
            self.reason = f"{type(error).__name__}: {str(error)[:320]}"

    def require_healthy(self) -> None:
        if self.reason is not None:
            raise RuntimeError(f"earlier RSS observation failed: {self.reason}")


def _boundary(current: int | None, peak: int, elapsed: float) -> None:
    if _reading(peak) < _reading(current):
        raise ValueError("sampled peak below current RSS")
    if not isfinite(elapsed) or not 0 <= elapsed <= line.WALL:
        raise ValueError("wall guard exceeded or unavailable")


def _suppress(report: REPORT) -> None:
    report.update(status="incomplete", comparisons={})
    for item in report["arms"].values():
        item.pop("summary", None)


def _attempt(pin: REPORT) -> REPORT:
    report = _new_report(pin)
    fault = _RssFault()
    admission = Lock()

    def read_current() -> int:
        # The sampler's public snapshot can still contain a valid older peak
        # after a background fault. Serialize both readers at the source.
        with admission:
            fault.require_healthy()
            try:
                return _live_rss()
            except Exception as error:
                fault.remember(error)
                raise

    sampler = ProcessRssSampler(read_rss_bytes=read_current)
    began = perf_counter()

    def guard() -> None:
        current = sampler.sample()
        snapshot = sampler.snapshot()
        with admission:
            fault.require_healthy()
        elapsed = perf_counter() - began
        report["elapsed_seconds"] = elapsed if isfinite(elapsed) else None
        _boundary(current, snapshot.peak_bytes, elapsed)

    try:
        if any(os.environ.get(key) != "1" for key in THREADS):
            raise ValueError("all declared numerical thread controls must be one")
        if describe() != pin:
            raise ValueError("source or protocol changed before admission")
        with sampler, np.errstate(invalid="raise", over="raise", divide="raise"):
            guard()
            _execute(report, guard)
            guard()
            _aggregate(report)
            guard()
        guard()
        if describe() != pin:
            raise ValueError("source or protocol changed during the attempt")
        guard()
        report.update(status="complete", phase="complete")
    except Exception as error:
        _suppress(report)
        report["reason"] = f"{type(error).__name__}: {str(error)[:320]}"
        elapsed = perf_counter() - began
        report["elapsed_seconds"] = elapsed if isfinite(elapsed) else None
    finally:
        report["rss_observation_failure"] = fault.reason
        try:
            report["process_rss"] = asdict(sampler.snapshot())
        except RuntimeError:
            report["process_rss"] = None
    return report


def _bounded_receipt(report: REPORT) -> bytes:
    """Keep the paid ledger even if one invalid score prevents JSON publication."""
    if report["status"] != "complete":
        _suppress(report)
    try:
        raw = _encode(report) + b"\n"
        if len(raw) <= MAX_BYTES:
            return raw
        issue = "report exceeds one MiB"
    except (ValueError, TypeError, OverflowError, RecursionError) as error:
        issue = f"strict report encoding failed: {type(error).__name__}"

    # A partial export cannot license a favorable subset. Drop every trajectory
    # together and preserve all attempted and returned operations for every arm.
    _suppress(report)
    report["export_failure"] = issue
    # Malformed teacher data must never be re-encoded in the failure path.
    # Physical step charges live in work, independently of the public rows.
    for entry in report["teacher"]:
        entry.pop("rows", None)
    for item in report["arms"].values():
        item["case_count_before_export_fault"] = len(item.pop("development"))
        item.pop("wiring", None)
    raw = _encode(report) + b"\n"
    if len(raw) > MAX_BYTES:
        raise ValueError("bounded failure receipt exceeds original cap")
    return raw


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--describe", action="store_true")
    mode.add_argument("--output", type=Path)
    parser.add_argument("--expect-sha256")
    options = parser.parse_args(argv)
    pin = describe()
    if options.describe:
        if options.expect_sha256 is not None:
            parser.error("description accepts no execution pin")
        print(json.dumps(pin, sort_keys=True, indent=2, allow_nan=False))
        return 0
    if options.expect_sha256 != pin["sha256"]:
        parser.error("execution requires the independently frozen full description digest")
    try:
        with options.output.open("xb") as stream:
            report = _attempt(pin)
            stream.write(_bounded_receipt(report))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
