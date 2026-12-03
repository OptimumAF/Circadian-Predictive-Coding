"""Read-only CPU features from a pinned official V-JEPA 2 release."""

from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from importlib import import_module, metadata
import json
from pathlib import Path
import os
import stat
from time import perf_counter_ns
from typing import Any

import numpy as np
from numpy.typing import NDArray


MODEL_ID = "facebook/vjepa2-vitl-fpc64-256"
MODEL_REVISION = "b3c1679b7c34d3255ef3547f27c7b226aefab26f"
TRANSFORMERS_VERSION = "4.57.6"
CLIP_SHAPE = (4, 256, 256, 3)
TOKEN_SHAPE = (1, 512, 1024)
MODEL_FILES = (
    ("config.json", 785, "3dec96fe962e94e569182d3a7b9ef0dd74b6b8c89c337a428e43e10d593e70c9"),
    (
        "video_preprocessor_config.json",
        1298,
        "d2fab4418fc0390b62c4cd72ade56908a7929f80c62288adbe10dd8d23421227",
    ),
    (
        "model.safetensors",
        1303947864,
        "25466aef85727d16546c6cf8c99f12fcfad9cbca8225d45f23685e2e025b786b",
    ),
)
CLIP_BYTES = int(np.prod(CLIP_SHAPE))
Clip = NDArray[np.uint8]


def describe_vjepa2() -> dict[str, Any]:
    return dict(
        schema_id="vjepa2_frozen_rgb_features_v1",
        model_id=MODEL_ID,
        model_revision=MODEL_REVISION,
        assets={name: dict(bytes=size, sha256=digest) for name, size, digest in MODEL_FILES},
        transformers=TRANSFORMERS_VERSION,
        input_shape=CLIP_SHAPE,
        input_dtype="uint8 RGB",
        frame_order="all four supplied frames in input order; no resampling",
        pooling="arithmetic mean of encoder tokens along the token dimension",
        output_width=1024,
        torch_dtype="float32",
        device="cpu",
        attention="sdpa",
    )


def validate_clip(clip: Clip) -> None:
    if type(clip) is not np.ndarray or clip.dtype != np.uint8 or clip.shape != CLIP_SHAPE:
        raise ValueError("one clip requires exactly four chronological 256x256 uint8 RGB frames")


def read_clip(path: Path) -> Clip:
    """Read a bounded NumPy clip without unpickling or trusting its array extent."""
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("clip must be a local regular NumPy file")
    if not CLIP_BYTES < info.st_size <= CLIP_BYTES + 1024 + 12:
        raise ValueError("clip file size exceeds the fixed frame or header allowance")
    with path.open("rb") as stream:
        magic = np.lib.format.read_magic(stream)
        if magic == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(
                stream, max_header_size=1024
            )
        elif magic == (2, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(
                stream, max_header_size=1024
            )
        else:
            raise ValueError("clip must use NumPy array format 1.0 or 2.0")
        if shape != CLIP_SHAPE or fortran or dtype != np.uint8:
            raise ValueError("clip header must declare four C-order 256x256 uint8 RGB frames")
        pixels = stream.read(CLIP_BYTES + 1)
    if len(pixels) != CLIP_BYTES:
        raise ValueError("clip has incomplete or extra pixel bytes")
    return np.frombuffer(pixels, dtype=np.uint8).reshape(CLIP_SHAPE)


def _identity(path: Path) -> tuple[int, int, int, int, int]:
    source = path.lstat()
    if not stat.S_ISREG(source.st_mode):
        raise ValueError(f"V-JEPA 2 asset must be a local regular file: {path.name}")
    return source.st_dev, source.st_ino, source.st_size, source.st_mtime_ns, source.st_ctime_ns


def _verify_assets(directory: Path) -> dict[Path, tuple[int, int, int, int, int]]:
    expected = {name for name, _, _ in MODEL_FILES}
    if not directory.is_dir() or {p.name for p in directory.iterdir()} != expected:
        raise ValueError("checkpoint directory must contain the three pinned V-JEPA 2 files")
    identities = {}
    for name, size, digest in MODEL_FILES:
        path = directory / name
        before = _identity(path)
        if before[2] != size:
            raise ValueError(f"pinned V-JEPA 2 asset size differs: {name}")
        hasher = sha256()
        with path.open("rb") as source:
            if os.fstat(source.fileno()).st_size != size:
                raise ValueError(f"pinned V-JEPA 2 asset size changed: {name}")
            remaining = size
            while remaining:
                chunk = source.read(min(remaining, 1024**2))
                if not chunk:
                    raise ValueError(f"pinned V-JEPA 2 asset ended early: {name}")
                hasher.update(chunk)
                remaining -= len(chunk)
            if source.read(1):
                raise ValueError(f"pinned V-JEPA 2 asset grew while read: {name}")
        if hasher.hexdigest() != digest or _identity(path) != before:
            raise ValueError(f"pinned V-JEPA 2 asset digest differs: {name}")
        identities[path] = before
    return identities


def _load_offline(directory: Path) -> tuple[Any, Any, Any, dict[str, Any]]:
    try:
        torch = import_module("torch")
        transformers = import_module("transformers")
    except ImportError as error:
        raise ValueError(
            "V-JEPA 2 requires the optional local Torch/Transformers installation"
        ) from error
    if transformers.__version__ != TRANSFORMERS_VERSION:
        raise ValueError(f"V-JEPA 2 requires Transformers {TRANSFORMERS_VERSION}")
    processor = transformers.VJEPA2VideoProcessor.from_pretrained(directory, local_files_only=True)
    model, loading = transformers.VJEPA2Model.from_pretrained(
        directory,
        local_files_only=True,
        use_safetensors=True,
        output_loading_info=True,
        dtype=torch.float32,
        attn_implementation="sdpa",
    )
    if any(
        loading.get(key)
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    ):
        raise ValueError("official V-JEPA 2 weights did not load completely")
    versions = {
        name: metadata.version(name)
        for name in ("torch", "torchvision", "numpy", "transformers", "safetensors")
    }
    runtime = dict(
        versions=versions,
        cpu_capability=torch.backends.cpu.get_cpu_capability(),
        torch_threads=torch.get_num_threads(),
    )
    return (
        model.to(device="cpu", dtype=torch.float32).eval().requires_grad_(False),
        processor,
        torch,
        runtime,
    )


@dataclass(frozen=True)
class FrozenVjepa2:
    """Verified local encoder with a stable per-clip feature identity."""

    _model: Any
    _processor: Any
    _torch: Any
    _runtime: dict[str, Any]
    _adapter_sha256: str
    asset_verification_ns: int
    model_load_ns: int

    @classmethod
    def load(cls, directory: Path) -> "FrozenVjepa2":
        started = perf_counter_ns()
        identities = _verify_assets(directory)
        adapter_sha256 = sha256(Path(__file__).read_bytes()).hexdigest()
        verified = perf_counter_ns()
        model, processor, torch, runtime = _load_offline(directory)
        if any(_identity(path) != identity for path, identity in identities.items()):
            raise ValueError("pinned V-JEPA 2 files changed during model loading")
        return cls(
            model,
            processor,
            torch,
            runtime,
            adapter_sha256,
            verified - started,
            perf_counter_ns() - verified,
        )

    def encode(self, clip: Clip) -> dict[str, Any]:
        validate_clip(clip)
        frames = np.array(clip, copy=True, order="C")
        provenance = dict(
            protocol=describe_vjepa2(),
            runtime=deepcopy(self._runtime),
            adapter_sha256=self._adapter_sha256,
            clip_sha256=sha256(frames.tobytes()).hexdigest(),
        )
        identity = sha256(
            json.dumps(provenance, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        started = perf_counter_ns()
        batch = self._processor(videos=frames, do_sample_frames=False, return_tensors="pt")
        pixels = batch["pixel_values_videos"]
        if tuple(pixels.shape) != (1, 4, 3, 256, 256):
            raise ValueError("official V-JEPA 2 processor returned an unexpected frame layout")
        prepared = perf_counter_ns()
        with self._torch.inference_mode():
            tokens = self._model.get_vision_features(pixels)
            encoded = perf_counter_ns()
            if tuple(tokens.shape) != TOKEN_SHAPE:
                raise ValueError("official V-JEPA 2 encoder returned an unexpected token shape")
            embedding = tokens.mean(dim=1)[0].numpy()
            if embedding.dtype != np.float32 or not np.isfinite(embedding).all():
                raise ValueError(
                    "official V-JEPA 2 encoder returned a nonfinite or foreign feature"
                )
        return dict(
            feature_identity=identity,
            provenance=provenance,
            feature_sha256=sha256(embedding.astype("<f4", copy=False).tobytes()).hexdigest(),
            feature=embedding.tolist(),
            timings_ns=dict(
                preprocess=prepared - started,
                encoder=encoded - prepared,
                pooling=perf_counter_ns() - encoded,
            ),
        )
