"""Script the original retention clock across the last owned serving copies."""

from copy import deepcopy

import pytest

from src.app import serving_promotion
from test_retention_expiry import promotion_fixture


@pytest.mark.parametrize("hit", [True, False], ids=["hit_metadata", "miss_cache_value"])
def test_expiry_during_final_copy_refuses_frame_and_slot_then_allows_cleanup(monkeypatch, hit):
    actor, _, _, wall, driver = promotion_fixture()
    try:
        assert not actor.serve([0], now=1).cache_hit
        assert actor.serve([0], now=2).cache_hit
        assert not actor.serve([1], now=2).cache_hit
        original = actor._slot
        before = actor.serving_snapshot()
        assert len(before.cache) == 2
        wall.value = 1.99
        copies = 0

        def delayed_copy(value):
            nonlocal copies
            result = deepcopy(value)
            if hit and value is original.bundle.metadata:
                wall.value = 2.0
            if not hit and value == [0.5]:
                # Miss: native output, detached response, then retained cache entry.
                copies += 1
                if copies == 3:
                    wall.value = 2.0
            return result

        with monkeypatch.context() as patch:
            patch.setattr(serving_promotion, "deepcopy", delayed_copy)
            with pytest.raises(ValueError, match="expired"):
                # At tick four the first key expires, while the other is still a hit.
                actor.serve([1] if hit else [0], now=4)
        assert wall.value == 2.0
        assert actor._slot is original
        assert actor._slot.bundle.cache == before.cache
        assert actor._slot.bundle.last_cache_tick == before.last_cache_tick
        with pytest.raises(ValueError, match="expired"):
            actor.serve([1], now=4)
        assert driver.poll_once().outcome == "purged"
        assert actor._slot.bundle.cache == actor._slot.bundle.metadata == {}
        fresh = actor.serve([1], now=4)
        assert not fresh.cache_hit and fresh.metadata == {}
        assert fresh.generation == before.generation + 1  # Purge invalidates rollback authority.
        assert fresh.actor_version == before.actor_version and fresh.prediction == [0.8]
        assert actor.serve([1], now=4).cache_hit
    finally:
        assert driver.stop()
