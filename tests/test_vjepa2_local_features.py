"""Pinned asset, frame and feature boundaries with fake V-JEPA 2 ports."""

from contextlib import nullcontext
from hashlib import sha256
import json
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from scripts.run_vjepa2_local_features import main
from src.adapters import vjepa2_local_features as adapter


@pytest.fixture
def assets(monkeypatch, tmp_path):
    root = tmp_path / "local-model"
    root.mkdir()
    entries = []
    for name, _, _ in adapter.MODEL_FILES:
        data = name.encode()
        (root / name).write_bytes(data)
        entries.append((name, len(data), sha256(data).hexdigest()))
    monkeypatch.setattr(adapter, "MODEL_FILES", tuple(entries))
    return root


@pytest.fixture
def fake_ports(monkeypatch):
    observed: dict[str, list[Any]] = {"loads": [], "inputs": []}

    class Processor:
        def __call__(self, *, videos, do_sample_frames, return_tensors):
            assert do_sample_frames is False and return_tensors == "pt"
            assert videos.shape == adapter.CLIP_SHAPE
            observed["inputs"].append(videos.copy())
            transformed = videos.astype(np.float32).transpose(0, 3, 1, 2)[None, ...]
            return {"pixel_values_videos": transformed}

    class Tokens:
        shape = adapter.TOKEN_SHAPE

        def __init__(self, color):
            self.color = color

        def mean(self, *, dim):
            assert dim == 1
            return [SimpleNamespace(numpy=lambda: np.full(1024, self.color, dtype=np.float32))]

    class Model:
        def get_vision_features(self, values):
            return Tokens(values[0, 0, 0, 0, 0])

    def load(root):
        observed["loads"].append(root)
        return Model(), Processor(), SimpleNamespace(inference_mode=nullcontext), {"fake": True}

    monkeypatch.setattr(adapter, "_load_offline", load)
    return observed


def test_should_bind_local_assets_and_version_features_to_exact_content(assets, fake_ports):
    owner = adapter.FrozenVjepa2.load(assets)
    zero = np.zeros(adapter.CLIP_SHAPE, dtype=np.uint8)
    changed = zero.copy()
    changed[0, 0, 0, 0] = 1
    first, second, other = (owner.encode(clip) for clip in (zero, zero, changed))
    assert first["feature_identity"] == second["feature_identity"] != other["feature_identity"]
    assert first["feature_sha256"] == second["feature_sha256"] != other["feature_sha256"]
    assert len(first["feature"]) == len(other["feature"]) == 1024
    assert fake_ports["loads"] == [assets] and len(fake_ports["inputs"]) == 3
    assert first["provenance"]["clip_sha256"] != other["provenance"]["clip_sha256"]
    assert set(first["timings_ns"]) == {"preprocess", "encoder", "pooling"}
    first["provenance"]["runtime"]["changed_by_caller"] = True
    assert owner.encode(zero)["feature_identity"] == second["feature_identity"]
    assert all(value >= 0 for value in first["timings_ns"].values())


@pytest.mark.parametrize("fault", ["missing", "foreign", "length", "bytes"])
def test_should_refuse_unpinned_model_before_any_library_load(assets, monkeypatch, fault):
    source = assets / "model.safetensors"
    if fault == "missing":
        source.rename(assets / "wrong-file")
    elif fault == "foreign":
        (assets / "other.json").write_bytes(b"{}")
    elif fault == "length":
        source.write_bytes(b"short")
    else:
        source.write_bytes(b"x" * source.stat().st_size)
    monkeypatch.setattr(adapter, "_load_offline", lambda *_: pytest.fail("invalid assets loaded"))
    with pytest.raises(ValueError, match="pinned V-JEPA 2"):
        adapter.FrozenVjepa2.load(assets)


@pytest.mark.parametrize("fault", ["dtype", "extent", "oversized", "trailing", "order"])
def test_should_refuse_unbounded_or_incompatible_frame_file(tmp_path, fault):
    clip = np.zeros(adapter.CLIP_SHAPE, dtype=np.uint8)
    path = tmp_path / "bad.npy"
    if fault == "dtype":
        clip = np.zeros(adapter.CLIP_SHAPE, dtype=np.int8)
    elif fault == "extent":
        clip = clip[:, :128]
    elif fault == "order":
        clip = np.asfortranarray(clip)
    np.save(path, clip, allow_pickle=False)
    if fault in ("oversized", "trailing"):
        with path.open("ab") as output:
            output.write(b"x" * (1024 if fault == "oversized" else 1))
    with pytest.raises(ValueError, match="clip"):
        adapter.read_clip(path)


def test_should_read_each_exact_clip_and_refuse_output_replacement(assets, fake_ports, tmp_path):
    clip = tmp_path / "clip.npy"
    np.save(clip, np.zeros(adapter.CLIP_SHAPE, dtype=np.uint8), allow_pickle=False)
    output = tmp_path / "feature.json"
    arguments = [
        "--model-dir",
        str(assets),
        "--clip",
        str(clip),
        "--clip",
        str(clip),
        "--output",
        str(output),
    ]
    assert main(arguments) == 0
    before = output.read_bytes()
    report = json.loads(before)
    assert report["status"] == "complete" and len(report["features"]) == 2
    assert report["features"][0]["feature_identity"] == report["features"][1]["feature_identity"]
    with pytest.raises(SystemExit, match="2"):
        main(arguments)
    assert output.read_bytes() == before and fake_ports["loads"] == [assets]
