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


@pytest.fixture
def captured_features(assets, fake_ports, tmp_path):
    clip = np.zeros(adapter.CLIP_SHAPE, dtype=np.uint8)
    clip[0, 0, 0, 0] = 1
    bound = adapter.FrozenVjepa2.load(assets)
    feature = bound.encode(clip)
    feature["provenance"]["runtime"] = {
        "versions": {
            "torch": "2.10.0+cpu",
            "torchvision": "0.25.0+cpu",
            "numpy": "2.4.6",
            "transformers": adapter.TRANSFORMERS_VERSION,
            "safetensors": "0.8.0",
        },
        "cpu_capability": "test",
        "torch_threads": 1,
    }
    keys = json.dumps(feature["provenance"], sort_keys=True, separators=(",", ":")).encode()
    feature["feature_identity"] = sha256(keys).hexdigest()
    report = dict(status="complete", reason=None, load={"model_load_ns": 0}, features=[feature])
    source = tmp_path / "frozen.json"
    source.write_bytes(json.dumps(report).encode())
    return source, report, clip


def test_should_replay_exact_ordered_features_without_loading_an_encoder(
    captured_features, monkeypatch, tmp_path
):
    source, _, clip = captured_features
    digest = sha256(source.read_bytes()).hexdigest()
    clip_path = tmp_path / "query.npy"
    np.save(clip_path, clip)
    monkeypatch.setattr(adapter.FrozenVjepa2, "load", lambda *a: pytest.fail("loaded checkpoint"))
    output = tmp_path / "reused.json"
    args = [
        "--saved-report",
        str(source),
        "--saved-report-sha256",
        digest,
        "--clip",
        str(clip_path),
        "--clip",
        str(clip_path),
        "--output",
        str(output),
    ]
    assert main(args) == 0
    output_record = json.loads(output.read_bytes())
    assert output_record["load"] is None
    read = output_record["cached_read"]
    assert read["native_loads"] == read["native_forwards"] == 0
    assert read["returned"] == 2 and read["report_sha256"] == digest
    expected = json.loads(source.read_bytes())["features"][0]
    expected.pop("timings_ns")
    assert output_record["features"] == [expected, expected]
    assert sha256(source.read_bytes()).hexdigest() == digest
    with pytest.raises(SystemExit):
        main([*args, "--model-dir", str(tmp_path)])


@pytest.mark.parametrize(
    "change", ["wrong_pin", "changed_frame_order", "changed_vector", "foreign_recipe", "duplicate"]
)
def test_should_refuse_unsound_replay(captured_features, change):
    from copy import deepcopy
    from src.adapters.vjepa2_feature_replay import replay_frozen_features

    source, saved, clip = captured_features
    expected = sha256(source.read_bytes()).hexdigest()
    if change == "wrong_pin":
        expected = "0" * 64
    elif change == "changed_frame_order":
        clip = np.ascontiguousarray(clip[::-1])
    else:
        row = saved["features"][0]
        if change == "changed_vector":
            row["feature"][0] = 7.0
        elif change == "foreign_recipe":
            row["provenance"]["protocol"]["pooling"] = "foreign"
        else:
            alternate = deepcopy(row)
            alternate["feature"][0] = 7.0
            alternate["feature_sha256"] = sha256(
                np.asarray(alternate["feature"], dtype="<f4").tobytes()
            ).hexdigest()
            saved["features"].append(alternate)
        payload = json.dumps(saved).encode()
        source.write_bytes(payload)
        expected = sha256(payload).hexdigest()
    with pytest.raises(ValueError):
        replay_frozen_features(source, expected_sha256=expected, clips=[clip])
