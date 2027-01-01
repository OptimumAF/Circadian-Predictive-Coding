"""Exercise both public serving reads at the original auxiliary retention deadline."""

from copy import deepcopy

import pytest

from src.app import serving_promotion
from test_retention_expiry import promotion_fixture


@pytest.mark.parametrize("method", ["serving_snapshot", "serving_snapshot_if_idle"])
@pytest.mark.parametrize("finish", [1.99, 2.0], ids=["still_live", "at_deadline"])
def test_snapshot_checks_original_clock_after_copying_metadata(monkeypatch, method, finish):
    actor, _, _, wall, driver = promotion_fixture()
    try:
        assert not actor.serve([0], now=1).cache_hit
        original = actor._slot
        read = getattr(actor, method)
        before = read()
        assert before.metadata == {"raw": [1]} and len(before.cache) == 1
        wall.value = 1.98

        def delayed_copy(value):
            result = deepcopy(value)
            if value is original.bundle.metadata:
                # The final owned copy can consume the remaining retention time.
                wall.value = finish
            return result

        with monkeypatch.context() as patch:
            patch.setattr(serving_promotion, "deepcopy", delayed_copy)
            if finish == 2.0:
                with pytest.raises(ValueError, match="expired"):
                    read()
            else:
                snapshot = read()
                assert snapshot == before
                snapshot.cache.clear()
                snapshot.metadata.clear()

        assert wall.value == finish
        assert actor._slot is original
        assert original.bundle.cache == before.cache
        assert original.bundle.metadata == before.metadata
        assert original.bundle.last_cache_tick == before.last_cache_tick
        if finish == 2.0:
            # A refusal must release the gate so the original owner can purge.
            assert driver.poll_once().outcome == "purged"
            fresh = read()
            assert fresh.cache == fresh.metadata == {}
            assert fresh.actor_version == before.actor_version
            assert fresh.generation == before.generation + 1
        else:
            assert read() == before
    finally:
        assert driver.stop()
