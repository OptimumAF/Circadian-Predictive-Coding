"""Exercise the two ledger pins without reading a saved ledger."""

import pytest

from scripts.export_development_roles import PINS, _check_identity


def test_development_sizes_use_the_ledger_limit() -> None:
    assert len(PINS) == 2
    for count, digest in PINS.values():
        assert count == 43_831_409
        _check_identity(count, digest)
        with pytest.raises(ValueError):
            _check_identity(count + 1, digest)
        with pytest.raises(ValueError):
            _check_identity(count, digest[:-1])
