"""Fixed scene-disjoint motion classification with a frozen V-JEPA 2 encoder."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns
from typing import Any

import numpy as np

from src.adapters.vjepa2_local_features import CLIP_SHAPE, Clip, FrozenVjepa2
from src.core.categorical_probability_scores import probability_scores
from src.core.wide_categorical_linear_fit import (
    fit_wide_categorical_linear,
    predict_wide_categorical_linear,
)


@dataclass(frozen=True)
class Scene:
    name: str
    left: int
    top: int
    dx: int
    size: int
    marker: tuple[int, int, int]
    background_shift: int


TRAIN = (
    Scene("train-a", 18, 53, 30, 18, (214, 36, 38), 3),
    Scene("train-b", 31, 144, 27, 24, (192, 29, 29), 11),
    Scene("train-c", 27, 86, 38, 22, (231, 32, 40), 17),
    Scene("train-d", 45, 118, 26, 30, (202, 51, 33), 23),
)
DEVELOPMENT = (
    Scene("development-e", 64, 180, 32, 20, (249, 62, 54), 31),
    Scene("development-f", 56, 25, 39, 27, (179, 40, 56), 43),
)
METHODS = ("frozen_vjepa2", "rgb_centroid")


def describe() -> dict[str, Any]:
    return dict(
        schema_id="vjepa2_scene_disjoint_motion_probe_v1",
        train_scenes=[scene.name for scene in TRAIN],
        development_scenes=[scene.name for scene in DEVELOPMENT],
        fit_definition="wide one-hot minimum-norm least squares with intercept",
        methods=list(METHODS),
        encoder_features="pooled encoder feature, L2 normalized per clip",
        centroid_features="last minus first red marker x centroid / 255",
        labels={"0": "left", "1": "right"},
        scene_pair="chronological clip and exact reversed frame order",
        score_scope="separate whole development scenes; no final evaluation",
    )


def render_scene(scene: Scene) -> Clip:
    frames = np.zeros(CLIP_SHAPE, dtype=np.uint8)
    x = np.arange(256, dtype=np.uint16)
    frames[:, :, :, 1] = ((x[None, :] + scene.background_shift) % 64 + 16)[None, ...]
    frames[:, :, :, 2] = ((x[:, None] + 2 * scene.background_shift) % 96)[None, ...]
    for index in range(4):
        left = scene.left + scene.dx * index
        frames[index, scene.top : scene.top + scene.size, left : left + scene.size] = scene.marker
    return frames


def _centroid_feature(frames: Clip) -> float:
    first, last = [np.nonzero(frames[index, :, :, 0] >= 128)[1] for index in (0, -1)]
    if not len(first) or not len(last):
        raise ValueError("RGB centroid requires a visible red marker in both endpoint frames")
    return float(last.mean() - first.mean()) / 255.0


def _measure_scenes(
    encoder: FrozenVjepa2,
    scenes: tuple[Scene, ...],
    phase: str,
    seen: set[str],
    records: list[dict[str, Any]],
    work: dict[str, int],
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    frozen, raw, targets = [], [], []
    for scene in scenes:
        forward = render_scene(scene)
        for direction, frames in ((1, forward), (0, np.ascontiguousarray(forward[::-1]))):
            digest = sha256(frames.tobytes()).hexdigest()
            if digest in seen:
                raise ValueError("identical pixels are not permitted across fixture clips")
            seen.add(digest)
            work[phase + "_encoder_attempts"] += 1
            feature = encoder.encode(frames)
            work[phase + "_encoder_returned"] += 1
            row: dict[str, Any] = dict(
                phase=phase, scene=scene.name, clip_sha256=digest, encoder=feature
            )
            records.append(row)
            vector = np.asarray(feature["feature"], dtype=np.float64)
            norm = np.linalg.norm(vector)
            if vector.shape != (1024,) or not np.isfinite(norm) or norm <= 0:
                raise ValueError("frozen feature vector must have finite nonzero norm")
            centroid = _centroid_feature(frames)
            frozen.append(vector / norm)
            raw.append([centroid])
            targets.append([direction])
            row.update(label=direction, rgb_centroid=centroid)
    return {
        "frozen_vjepa2": np.asarray(frozen, dtype=np.float64),
        "rgb_centroid": np.asarray(raw, dtype=np.float64),
    }, np.asarray(targets, dtype=np.float64)


def run_motion_probe(directory: Path) -> dict[str, Any]:
    work = dict(
        train_encoder_attempts=0,
        train_encoder_returned=0,
        fit_attempts=0,
        fits_returned=0,
        development_encoder_attempts=0,
        development_encoder_returned=0,
        scored_rows=0,
    )
    records: list[dict[str, Any]] = []
    report: dict[str, Any] = dict(
        protocol=describe(),
        status="incomplete",
        reason=None,
        work=work,
        encoder_load=None,
        clips=records,
        comparisons={},
    )
    try:
        if {scene.name for scene in TRAIN} & {scene.name for scene in DEVELOPMENT}:
            raise ValueError("whole scene identities overlap between TRAIN and development")
        encoder = FrozenVjepa2.load(directory)
        report["encoder_load"] = dict(
            asset_verification_ns=encoder.asset_verification_ns, model_load_ns=encoder.model_load_ns
        )
        seen: set[str] = set()
        train, train_labels = _measure_scenes(encoder, TRAIN, "train", seen, records, work)
        fits = {}
        for method in METHODS:
            work["fit_attempts"] += 1
            started = perf_counter_ns()
            model = fit_wide_categorical_linear(train[method], train_labels, 2)
            work["fits_returned"] += 1
            fits[method] = model
            report["comparisons"][method] = dict(
                fit_rows=model.fit_rows,
                feature_width=model.feature_dim,
                fit_rank=model.rank,
                train_squared_error=model.squared_error,
                fit_ns=perf_counter_ns() - started,
                development=None,
            )
        development, labels = _measure_scenes(
            encoder, DEVELOPMENT, "development", seen, records, work
        )
        for method, model in fits.items():
            probabilities = predict_wide_categorical_linear(model, development[method])
            scores = probability_scores(probabilities, labels, 2)
            work["scored_rows"] += len(labels)
            report["comparisons"][method]["development"] = dict(
                probabilities=probabilities.tolist(), labels=labels[:, 0].tolist(), scores=scores
            )
        report["status"] = "complete"
    except (OSError, RuntimeError, ValueError, FloatingPointError) as error:
        report["reason"] = f"{type(error).__name__}: {error}"
    return report
