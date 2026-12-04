"""Generation, shape, and failure checks on actual bounded checkpoint files."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
from threading import Event

import numpy as np
import pytest

from src.adapters.coupled_checkpoint_codec import CoupledCheckpointCodec
from src.adapters.coupled_checkpoint_prediction import (
    BoundCoupledPredictor,
    CheckpointGeneration,
    ReloadableCoupledPredictor,
)
from test_coupled_checkpoint_codec import BINDING, LIMITS, snapshot

FEATURES = np.array([[0.2, -0.3, 0.1]], dtype=np.float64)


@pytest.fixture
def loaded(tmp_path):
    def file(name, bias, *, width=3):
        model = snapshot()
        parameters = replace(
            model.parameters,
            hidden_weights=(
                model.parameters.hidden_weights[0][:width],
                *model.parameters.hidden_weights[1:],
            ),
            output_bias=np.array([[bias]]),
        )
        raw = CoupledCheckpointCodec().encode(
            replace(model, parameters=parameters), binding=BINDING, limits=LIMITS
        )
        path = tmp_path / name
        path.write_bytes(raw)
        return path, sha256(raw).hexdigest()

    path, digest = file("a.json", 0.0)
    reader = ReloadableCoupledPredictor(
        path, binding=BINDING, limits=LIMITS, expected_sha256=digest
    )
    return reader, path, digest, file


def test_should_keep_active_and_rollback_owner_across_malformed_prepares(loaded, tmp_path):
    reader, a, digest_a, file = loaded
    b, digest_b = file("b.json", 0.4)
    invalid = tmp_path / "invalid.json"
    raw = b"malformed"
    invalid.write_bytes(raw)
    initial = reader.predict(FEATURES)
    assert initial.identity == CheckpointGeneration(0, digest_a)
    with pytest.raises(ValueError, match="digest"):
        reader.reload(b, expected_generation=0, expected_sha256="0" * 64)
    assert reader.current == initial.identity
    assert reader.reload(
        b, expected_generation=0, expected_sha256=digest_b
    ) == CheckpointGeneration(1, digest_b)
    with pytest.raises(ValueError):
        reader.reload(invalid, expected_generation=1, expected_sha256=sha256(raw).hexdigest())
    current = reader.predict(FEATURES)
    assert current.identity == CheckpointGeneration(1, digest_b)
    assert not np.array_equal(current.probabilities, initial.probabilities)
    a.unlink()
    assert reader.rollback(expected_generation=1) == CheckpointGeneration(2, digest_a)
    restored = reader.predict(FEATURES)
    np.testing.assert_array_equal(restored.probabilities, initial.probabilities)
    assert restored.identity == CheckpointGeneration(2, digest_a)
    with pytest.raises(ValueError, match="no retained"):
        reader.rollback(expected_generation=2)


def test_should_refuse_shape_changes_without_installing_rollback_state(loaded):
    reader, _, digest_a, file = loaded
    shape, digest = file("different-input.json", 0.4, width=2)
    with pytest.raises(ValueError, match="changes the serving"):
        reader.reload(shape, expected_generation=0, expected_sha256=digest)
    assert reader.current == CheckpointGeneration(0, digest_a)
    with pytest.raises(ValueError, match="no retained"):
        reader.rollback(expected_generation=0)


def test_should_refuse_stale_or_duplicate_before_reading_file(loaded, monkeypatch):
    reader, a, digest_a, _ = loaded
    monkeypatch.setattr(
        BoundCoupledPredictor, "load", lambda *a, **k: pytest.fail("unexpected load")
    )
    for version in (-1, 1, False):
        with pytest.raises(ValueError, match="exact active generation"):
            reader.reload(a, expected_generation=version, expected_sha256="b" * 64)
    with pytest.raises(ValueError, match="already active"):
        reader.reload(a, expected_generation=0, expected_sha256=digest_a)


def test_should_finish_inflight_prediction_on_its_original_generation(loaded, monkeypatch):
    reader, _, digest_a, file = loaded
    b, digest_b = file("b.json", 0.4)
    blocked, resume = Event(), Event()
    original = BoundCoupledPredictor.predict

    def predict(predictor, features):
        if predictor.checkpoint_sha256 == digest_a:
            blocked.set()
            assert resume.wait(5)
        return original(predictor, features)

    monkeypatch.setattr(BoundCoupledPredictor, "predict", predict)
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(reader.predict, FEATURES)
        try:
            assert blocked.wait(5)
            reader.reload(b, expected_generation=0, expected_sha256=digest_b)
            second = reader.predict(FEATURES)
        finally:
            resume.set()
        initial = first.result(timeout=5)
    assert initial.identity == CheckpointGeneration(0, digest_a)
    assert second.identity == CheckpointGeneration(1, digest_b)
    assert not np.array_equal(initial.probabilities, second.probabilities)


def test_should_refuse_competing_prepare_and_discard_candidate_after_independent_rollback(
    loaded, monkeypatch
):
    reader, _, digest_a, file = loaded
    b, digest_b = file("b.json", 0.4)
    c, digest_c = file("c.json", 0.8)
    reader.reload(b, expected_generation=0, expected_sha256=digest_b)
    blocked, resume = Event(), Event()
    original = BoundCoupledPredictor.load

    def load(path, **options):
        candidate = original(path, **options)
        blocked.set()
        assert resume.wait(5)
        return candidate

    monkeypatch.setattr(BoundCoupledPredictor, "load", load)
    with ThreadPoolExecutor(max_workers=1) as pool:
        inflight = pool.submit(reader.reload, c, expected_generation=1, expected_sha256=digest_c)
        try:
            assert blocked.wait(5)
            assert reader.predict(FEATURES).identity == CheckpointGeneration(1, digest_b)
            with pytest.raises(ValueError, match="preparation is already"):
                reader.reload(c, expected_generation=1, expected_sha256=digest_c)
            assert reader.rollback(expected_generation=1) == CheckpointGeneration(2, digest_a)
        finally:
            resume.set()
        with pytest.raises(ValueError, match="exact active generation"):
            inflight.result(timeout=5)
    assert reader.current == CheckpointGeneration(2, digest_a)
