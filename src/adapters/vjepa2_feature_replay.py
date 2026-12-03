"""Read versioned, digest-pinned frozen feature records without an encoder."""

from copy import deepcopy
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import stat
from typing import Any

import numpy as np

from src.adapters.numpy_checkpoint_frames import unique_pairs
from src.adapters.vjepa2_local_features import (
    Clip,
    TRANSFORMERS_VERSION,
    describe_vjepa2,
    validate_clip,
)
from src.core.checkpoint_codec import require_codec_digest

SAVED_REPORT_BYTES = 256 * 1024
FEATURE_WIDTH = 1024
FEATURE_MAX = float(np.finfo(np.float32).max)


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _invalid_constant(value: str) -> None:
    raise ValueError(f"nonfinite cached JSON value: {value}")


def _read_pinned_report(source: Path, digest: str, *, max_bytes: int = SAVED_REPORT_BYTES) -> bytes:
    require_codec_digest(digest)
    before = source.lstat()
    if not stat.S_ISREG(before.st_mode) or not 0 < before.st_size <= max_bytes:
        raise ValueError("saved feature report must be a bounded local regular file")
    with source.open("rb") as stream:
        raw = stream.read(max_bytes + 1)
    after = source.lstat()
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
    ) or len(raw) != before.st_size:
        raise ValueError("saved feature report changed during read")
    if sha256(raw).hexdigest() != digest:
        raise ValueError("saved feature report differs from the independently expected digest")
    return raw


def _validate_saved_row(row: Any, expected_protocol: bytes) -> str:
    if type(row) is not dict or set(row) != {
        "feature_identity",
        "provenance",
        "feature_sha256",
        "feature",
        "timings_ns",
    }:
        raise ValueError("saved frozen feature record has an unexpected schema")
    provenance = row["provenance"]
    if type(provenance) is not dict or set(provenance) != {
        "protocol",
        "runtime",
        "adapter_sha256",
        "clip_sha256",
    }:
        raise ValueError("saved feature provenance has an unexpected schema")
    if _canonical(provenance["protocol"]) != expected_protocol:
        raise ValueError("saved feature schema or pinned encoder configuration changed")
    runtime = provenance["runtime"]
    if type(runtime) is not dict or set(runtime) != {"versions", "cpu_capability", "torch_threads"}:
        raise ValueError("saved feature runtime identity is incomplete")
    versions = runtime["versions"]
    if (
        type(versions) is not dict
        or set(versions) != {"torch", "torchvision", "numpy", "transformers", "safetensors"}
        or any(type(value) is not str or not value for value in versions.values())
        or versions["transformers"] != TRANSFORMERS_VERSION
        or type(runtime["cpu_capability"]) is not str
        or not runtime["cpu_capability"]
        or type(runtime["torch_threads"]) is not int
        or runtime["torch_threads"] <= 0
    ):
        raise ValueError("saved feature runtime identity is incompatible")
    for key in ("adapter_sha256", "clip_sha256"):
        require_codec_digest(provenance[key])
    require_codec_digest(row["feature_identity"])
    require_codec_digest(row["feature_sha256"])
    if sha256(_canonical(provenance)).hexdigest() != row["feature_identity"]:
        raise ValueError("saved computation identity does not match feature provenance")
    values = row["feature"]
    if (
        type(values) is not list
        or len(values) != FEATURE_WIDTH
        or any(
            type(value) is not float or not isfinite(value) or abs(value) > FEATURE_MAX
            for value in values
        )
    ):
        raise ValueError("saved features require 1024 finite float32 values")
    vector = np.asarray(values, dtype="<f4")
    if vector.tolist() != values or sha256(vector.tobytes()).hexdigest() != row["feature_sha256"]:
        raise ValueError("saved feature values do not match their exact float32 digest")
    return provenance["clip_sha256"]


def replay_frozen_features(source: Path, *, expected_sha256: str, clips: list[Clip]) -> list[dict]:
    if type(clips) is not list or not 1 <= len(clips) <= 4:
        raise ValueError("saved feature replay requires one to four clips")
    raw = _read_pinned_report(source, expected_sha256)
    report = json.loads(
        raw.decode("utf-8"), object_pairs_hook=unique_pairs, parse_constant=_invalid_constant
    )
    if (
        type(report) is not dict
        or set(report) != {"status", "reason", "load", "features"}
        or report["status"] != "complete"
        or report["reason"] is not None
        or type(report["load"]) is not dict
        or type(report["features"]) is not list
        or not 1 <= len(report["features"]) <= 4
    ):
        raise ValueError("saved feature replay requires a complete standalone encoder report")
    expected_protocol = _canonical(describe_vjepa2())
    by_clip: dict[str, dict] = {}
    for row in report["features"]:
        clip_digest = _validate_saved_row(row, expected_protocol)
        record = {k: v for k, v in row.items() if k != "timings_ns"}
        existing = by_clip.get(clip_digest)
        if existing is not None and record != existing:
            raise ValueError("saved reports disagree for the same ordered input clip")
        by_clip[clip_digest] = record
    result = []
    for clip in clips:
        validate_clip(clip)
        clip_digest = sha256(clip.tobytes(order="C")).hexdigest()
        if clip_digest not in by_clip:
            raise ValueError("ordered input clip is missing from the pinned feature report")
        result.append(deepcopy(by_clip[clip_digest]))
    return result
