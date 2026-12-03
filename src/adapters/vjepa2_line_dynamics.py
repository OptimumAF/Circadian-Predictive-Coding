"""Bounded visual-latent prediction on actual LineNavigation transitions."""

from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter_ns
from typing import Any

import numpy as np

from src.adapters.numpy_checkpoint_frames import unique_pairs
from src.adapters.vjepa2_feature_replay import (
    _canonical,
    _invalid_constant,
    _read_pinned_report,
    _validate_saved_row,
)
from src.adapters.vjepa2_local_features import Clip, FrozenVjepa2, describe_vjepa2
from src.adapters.vjepa2_motion_probe import Scene, render_scene
from src.core.coupled_energy import Array
from src.core.line_navigation import LineNavigation


@dataclass(frozen=True)
class ObservationStyle:
    goal: int
    marker: Scene
    offset: int
    stride: int


TRAIN = (
    ObservationStyle(-2, Scene("line-train-left", 0, 61, 0, 16, (216, 38, 50), 5), 40, 42),
    ObservationStyle(2, Scene("line-train-right", 0, 139, 0, 23, (229, 37, 55), 16), 31, 44),
)
DEVELOPMENT = (
    ObservationStyle(1, Scene("line-development-right", 0, 183, 0, 19, (195, 30, 37), 24), 22, 47),
    ObservationStyle(-1, Scene("line-development-left", 0, 93, 0, 26, (244, 53, 47), 34), 53, 38),
)
FRESH_DEVELOPMENT = (
    ObservationStyle(1, Scene("ridge-development-right", 0, 147, 0, 21, (223, 53, 62), 47), 25, 44),
    ObservationStyle(-1, Scene("ridge-development-left", 0, 112, 0, 28, (211, 51, 43), 54), 31, 39),
)
RIDGE = 0.01
ACTION_SCALE = 0.25
STARTS = (-1, 0, 1)
ROLLOUTS = ((-2, (1, 1, 1)), (2, (0, 0, 0)))
COUNTERFACTUAL_START = 0
ACTIONS = (0, 1)
METHODS = ("action_conditioned", "action_blind")
FEATURE_WIDTH = 1024
State = tuple[float, float]
TrainingRow = tuple[Array, int, Array]
Residual = Callable[[Array, int], Array]


def describe(*, cached_train: bool = False) -> dict[str, Any]:
    protocol = dict(
        protocol_id="vjepa2_line_navigation_residual_dynamics_v1",
        train_scenes=TRAIN,
        train_starts=STARTS,
        train_rows=12,
        development_scenes=DEVELOPMENT,
        development_rollouts=ROLLOUTS,
        counterfactual_start=COUNTERFACTUAL_START,
        methods=METHODS,
        action_labels={"0": "left", "1": "right"},
        native_encoder="fixed pooled V-JEPA 2 with per-observation L2 normalization",
        observation="four duplicate frames of the current state, rendered before encoder access",
        cadence="one LineNavigation action per step, RGB marker x moves by one scene stride",
        fit="least-squares residual mean per action or shared mean, same TRAIN transitions",
        measures="latent L2 error, recursive horizons, counterfactual separation and alignment",
        final_evaluation=False,
    )

    if cached_train:
        protocol.update(
            protocol_id="vjepa2_line_navigation_state_residual_v1",
            development_scenes=FRESH_DEVELOPMENT,
            methods=(*METHODS, "ridge_conditioned", "ridge_blind"),
            fit="both residual means plus centered dual ridge, each on the same 12 cached TRAIN pairs",
            ridge_penalty=RIDGE,
            signed_action_scale=ACTION_SCALE,
            recursive_normalization=False,
            max_new_encoder_calls=8,
        )
    return protocol


def _unit_feature(values: Any) -> Array:
    vector = np.asarray(values, dtype=np.float64)
    norm = np.linalg.norm(vector)
    if vector.shape != (FEATURE_WIDTH,) or not np.isfinite(norm) or not norm > 0:
        raise ValueError("visual state requires a finite nonzero pooled encoder vector")
    return vector / norm


def _read_train_cache(source: Path, digest: str):
    raw = _read_pinned_report(source, digest, max_bytes=1024**2)
    report = json.loads(raw, object_pairs_hook=unique_pairs, parse_constant=_invalid_constant)
    if (
        type(report) is not dict
        or report.get("status") != "complete"
        or report.get("reason") is not None
        or _canonical(report.get("protocol")) != _canonical_line_protocol()
    ):
        raise ValueError("TRAIN cache must contain the complete original visual dynamics report")
    rows = report.get("observations")
    if type(rows) is not list or len(rows) != 18:
        raise ValueError("TRAIN cache observation roster differs")
    expected = {
        (style.marker.name, position / 2, style.goal / 2): style
        for style in TRAIN
        for position in range(-2, 3)
    }
    vectors = {}
    clip_digests: set[str] = set()
    sources = []
    native_identity = None
    protocol = _canonical(describe_vjepa2())
    for row in rows:
        clip_digest = row["clip_sha256"]
        if clip_digest in clip_digests:
            raise ValueError("TRAIN cache repeats a clip identity")
        clip_digests.add(clip_digest)
        if row["role"] == "development":
            continue
        if row["role"] != "train":
            raise ValueError("TRAIN cache has an unexpected observation role")
        position, goal = row["state"]
        key = (row["scene"], position, goal)
        if key not in expected or key in vectors:
            raise ValueError("TRAIN cache state does not match the fixed roster")
        observation = render_observation(expected[key], (position, goal))
        encoder = row["encoder"]
        if (
            _validate_saved_row(encoder, protocol) != clip_digest
            or sha256(observation.tobytes()).hexdigest() != clip_digest
        ):
            raise ValueError("TRAIN cached encoder provenance differs from the rendered state")
        identity = (encoder["provenance"]["adapter_sha256"], encoder["provenance"]["runtime"])
        if native_identity is not None and identity != native_identity:
            raise ValueError("TRAIN cached native encoder identities differ")
        native_identity = identity
        vectors[key] = _unit_feature(encoder["feature"])
        sources.append(
            dict(
                scene=row["scene"],
                state=row["state"],
                clip_sha256=clip_digest,
                feature_sha256=encoder["feature_sha256"],
            )
        )
    if vectors.keys() != expected.keys() or native_identity is None:
        raise ValueError("TRAIN cache lacks one or more fixed states")
    training = []
    transitions = []
    for style in TRAIN:
        scene = style.marker.name
        goal = style.goal / 2
        for start in STARTS:
            for action in ACTIONS:
                before = start / 2, goal
                after = (start + 2 * action - 1) / 2, goal
                transitions.append(
                    dict(
                        scene=scene,
                        before=before,
                        action=action,
                        after=after,
                        terminal=after[0] == goal,
                    )
                )
                training.append((vectors[(scene, *before)], action, vectors[(scene, *after)]))
    if _canonical(transitions) != _canonical(report.get("train_transitions")):
        raise ValueError("TRAIN cache does not represent all twelve original transitions")
    reference = dict(
        sha256=digest,
        source_bytes=len(raw),
        reused_train_features=sources,
        original_development_features_used=0,
    )
    return tuple(training), transitions, clip_digests, native_identity, reference


def _canonical_line_protocol() -> bytes:
    # Dataclasses in the live descriptor are plain records on disk.
    return _canonical(json.loads(json.dumps(describe(), default=asdict)))


def _mean_delta(fit: tuple[Array, Array], _state: Array, action: int) -> Array:
    return fit[action]


def fit_ridge_residuals(rows: tuple[TrainingRow, ...], *, conditioned: bool) -> Residual:
    features = np.asarray([before for before, _, _ in rows])
    deltas = np.asarray([after - before for before, _, after in rows])

    def encode_action(action: int) -> float:
        return ACTION_SCALE * (2 * action - 1) if conditioned else 0.0

    actions = np.asarray([encode_action(action) for _, action, _ in rows])
    centered_inputs = features - features.mean(axis=0)
    centered_actions = actions - actions.mean()
    mean_delta = deltas.mean(axis=0)
    kernel = centered_inputs @ centered_inputs.T + np.outer(centered_actions, centered_actions)
    kernel += RIDGE * np.eye(len(rows))
    try:
        weights = np.linalg.solve(kernel, deltas - mean_delta)
    except np.linalg.LinAlgError as error:
        raise ValueError("state residual ridge fit failed") from error
    center = features.mean(axis=0)
    action_center = float(actions.mean())

    def residual(state: Array, action: int) -> Array:
        similarity = centered_inputs @ (state - center)
        similarity += centered_actions * (encode_action(action) - action_center)
        return mean_delta + similarity @ weights

    return residual


def render_observation(style: ObservationStyle, state: State) -> Clip:
    position, goal = state
    if goal != style.goal / 2 or position not in (-1.0, -0.5, 0.0, 0.5, 1.0):
        raise ValueError("public LineNavigation state does not match its render style")
    left = style.offset + (int(position * 2) + 2) * style.stride
    return render_scene(replace(style.marker, left=left))


def fit_residuals(rows: tuple[TrainingRow, ...], *, conditioned: bool) -> tuple[Array, Array]:
    """The means solve least squares for one independent residual per action."""
    deltas = [
        np.stack([after - before for before, act, after in rows if act == a]) for a in ACTIONS
    ]
    if conditioned:
        return deltas[0].mean(axis=0), deltas[1].mean(axis=0)
    average = np.concatenate(deltas).mean(axis=0)
    return average, average


class ObservationFeatures:
    def __init__(self, encoder: FrozenVjepa2, work: dict[str, int], records: list[dict[str, Any]]):
        self.encoder = encoder
        self.work = work
        self.records = records
        self.seen: set[str] = set()
        self.vectors: dict[tuple[str, ObservationStyle, State], Array] = {}

    def get(self, role: str, style: ObservationStyle, state: State) -> Array:
        key = (role, style, state)
        if key in self.vectors:
            self.work["observation_cache_hits"] += 1
            return self.vectors[key]
        clip = render_observation(style, state)
        digest = sha256(clip.tobytes()).hexdigest()
        if digest in self.seen:
            raise ValueError("identical observation pixels under different fixture identities")
        self.seen.add(digest)
        row: dict[str, Any] = dict(
            role=role, scene=style.marker.name, state=state, clip_sha256=digest
        )
        self.records.append(row)
        self.work[f"{role}_encoder_attempts"] += 1
        feature = self.encoder.encode(clip)
        self.work[f"{role}_encoder_returned"] += 1
        row["encoder"] = feature
        self.vectors[key] = _unit_feature(feature["feature"])
        return self.vectors[key]


def _environment(start: int, goal: int, work: dict[str, int]) -> LineNavigation:
    work["environment_attempts"] += 1
    env = LineNavigation(start, goal)
    work["environments_returned"] += 1
    return env


def _step(env: LineNavigation, action: int, work: dict[str, int], role: str) -> dict[str, Any]:
    before = env.observation
    if action not in env.legal_actions:
        raise ValueError("fixture action is illegal in its actual LineNavigation state")
    work[f"{role}_steps_attempted"] += 1
    step = env.step(action)
    work[f"{role}_steps_returned"] += 1
    return dict(before=before, action=action, after=step.observation, terminal=step.terminal)


def _forecast(state: Array, fit: Residual, action: int, work: dict[str, int]) -> Array:
    work["forecasts_attempted"] += 1
    output = state + fit(state, action)
    if not np.isfinite(output).all():
        raise ValueError("visual latent forecast is nonfinite")
    work["forecasts_returned"] += 1
    return output


def _rollout(style, start, actions, bank, fits, work, trace):
    env = _environment(start, style.goal, work)
    initial = bank.get("development", style, env.observation)
    state_by_method = dict.fromkeys(fits, initial)
    for horizon, action in enumerate(actions, start=1):
        step = _step(env, action, work, "development")
        measurements: dict[str, Any] = {}
        trace.append(dict(horizon=horizon, transition=step, forecasts=measurements))
        observed_before = bank.get("development", style, step["before"])
        actual = bank.get("development", style, step["after"])
        if step["terminal"] != (horizon == len(actions)):
            raise ValueError("real development episode ended at an unexpected step")
        for name, fit in fits.items():
            one = _forecast(observed_before, fit, action, work)
            recursive = _forecast(state_by_method[name], fit, action, work)
            state_by_method[name] = recursive
            measurements[name] = dict(
                one_step_l2=float(np.linalg.norm(one - actual)),
                open_loop_l2=float(np.linalg.norm(recursive - actual)),
            )


def _counterfactual(style, bank, fits, work, trace) -> dict[str, Any]:
    observed = []
    predicted: dict[str, list[Array]] = {name: [] for name in fits}
    for action in ACTIONS:
        env = _environment(COUNTERFACTUAL_START, style.goal, work)
        step = _step(env, action, work, "development")
        initial = bank.get("development", style, step["before"])
        actual = bank.get("development", style, step["after"])
        observed.append(actual)
        errors: dict[str, float] = {}
        trace.append(dict(transition=step, prediction_l2=errors))
        for name, fit in fits.items():
            vector = _forecast(initial, fit, action, work)
            predicted[name].append(vector)
            errors[name] = float(np.linalg.norm(vector - actual))
    observed_delta = observed[1] - observed[0]
    observed_dist = float(np.linalg.norm(observed_delta))
    comparison: dict[str, Any] = {"observed_l2": observed_dist}
    for name, (left, right) in predicted.items():
        diff = right - left
        dist = float(np.linalg.norm(diff))
        comparison[name] = dict(
            predicted_l2=dist,
            alignment=(
                float(np.clip((diff @ observed_delta) / (dist * observed_dist), -1.0, 1.0))
                if dist > 1e-12 and observed_dist > 1e-12
                else None
            ),
        )
    return comparison


def run_line_dynamics(
    directory: Path, *, train_cache: tuple[Path, str] | None = None
) -> dict[str, Any]:
    selected = train_cache is not None
    development = FRESH_DEVELOPMENT if selected else DEVELOPMENT
    methods = (*METHODS, "ridge_conditioned", "ridge_blind") if selected else METHODS
    work = dict.fromkeys(
        (
            "environment_attempts",
            "environments_returned",
            "train_steps_attempted",
            "train_steps_returned",
            "development_steps_attempted",
            "development_steps_returned",
            "train_encoder_attempts",
            "train_encoder_returned",
            "development_encoder_attempts",
            "development_encoder_returned",
            "observation_cache_hits",
            "fit_attempts",
            "fits_returned",
            "fit_rows_attempted",
            "fit_rows_returned",
            "forecasts_attempted",
            "forecasts_returned",
        ),
        0,
    )
    report: dict[str, Any] = dict(
        protocol=describe(cached_train=selected),
        status="incomplete",
        reason=None,
        work=work,
        encoder_load=None,
        observations=[],
        train_transitions=[],
        fits={},
        rollouts=[],
        counterfactual=[],
        comparison=None,
    )
    try:
        if {scene.goal for scene in TRAIN} & {scene.goal for scene in development}:
            raise ValueError("TRAIN and development goal IDs overlap")
        native_identity = None
        seen: set[str] = set()
        training: list[TrainingRow] = []
        if train_cache is not None:
            cached, transitions, seen, native_identity, reference = _read_train_cache(*train_cache)
            training = list(cached)
            report["train_transitions"] = transitions
            report["saved_training"] = reference
        else:
            encoder = FrozenVjepa2.load(directory)
            report["encoder_load"] = dict(
                asset_verification_ns=encoder.asset_verification_ns,
                model_load_ns=encoder.model_load_ns,
            )
            bank = ObservationFeatures(encoder, work, report["observations"])
            for style in TRAIN:
                for start in STARTS:
                    for action in ACTIONS:
                        step = _step(_environment(start, style.goal, work), action, work, "train")
                        report["train_transitions"].append(dict(scene=style.marker.name, **step))
                        current = bank.get("train", style, step["before"])
                        future = bank.get("train", style, step["after"])
                        training.append((current, action, future))
        fits: dict[str, Residual] = {}
        for name in methods:
            work["fit_attempts"] += 1
            work["fit_rows_attempted"] += len(training)
            started = perf_counter_ns()
            if name.startswith("ridge"):
                fit = fit_ridge_residuals(tuple(training), conditioned=name == "ridge_conditioned")
                centre = np.mean([row[0] for row in training], axis=0)
                residuals = [fit(centre, action) for action in ACTIONS]
            else:
                constant = fit_residuals(tuple(training), conditioned=name == METHODS[0])
                fit = partial(_mean_delta, constant)
                residuals = list(constant)
            elapsed = perf_counter_ns() - started
            fits[name] = fit
            work["fits_returned"] += 1
            work["fit_rows_returned"] += len(training)
            report["fits"][name] = dict(
                fit_ns=elapsed,
                rows=len(training),
                action_delta_l2=[float(np.linalg.norm(delta)) for delta in residuals],
                train_mean_l2=float(
                    np.mean(
                        [
                            np.linalg.norm(before + fit(before, action) - after)
                            for before, action, after in training
                        ]
                    )
                ),
            )
        if native_identity is not None:
            encoder = FrozenVjepa2.load(directory)
            report["encoder_load"] = dict(
                asset_verification_ns=encoder.asset_verification_ns,
                model_load_ns=encoder.model_load_ns,
            )
            if native_identity != (encoder._adapter_sha256, encoder._runtime):
                raise ValueError("fresh encoder runtime differs from the cached TRAIN identity")
            bank = ObservationFeatures(encoder, work, report["observations"])
            bank.seen.update(seen)
        for style, (start, actions) in zip(development, ROLLOUTS, strict=True):
            steps: list[Any] = []
            report["rollouts"].append(dict(scene=style.marker.name, steps=steps))
            _rollout(style, start, actions, bank, fits, work, steps)
        comparison = _counterfactual(development[0], bank, fits, work, report["counterfactual"])
        for name in methods:
            step_metrics = [
                row["forecasts"][name] for trace in report["rollouts"] for row in trace["steps"]
            ]
            comparison[name]["mean_one_step_l2"] = float(
                np.mean([s["one_step_l2"] for s in step_metrics])
            )
            comparison[name]["mean_open_loop_l2"] = float(
                np.mean([s["open_loop_l2"] for s in step_metrics])
            )
            comparison[name]["horizon_l2"] = [
                float(
                    np.mean(
                        [
                            row["forecasts"][name]["open_loop_l2"]
                            for trace in report["rollouts"]
                            for row in trace["steps"]
                            if row["horizon"] == horizon
                        ]
                    )
                )
                for horizon in range(1, len(ROLLOUTS[0][1]) + 1)
            ]
        report["comparison"] = comparison
        report["status"] = "complete"
    except (OSError, RuntimeError, ValueError, FloatingPointError, KeyError, TypeError) as error:
        report["reason"] = f"{type(error).__name__}: {error}"
    return report
