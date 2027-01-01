"""Literal approval controls, including under python -O with plain pytest assertions."""

from collections.abc import Callable
from typing import Any

import pytest

from scripts.run_clm_frozen_choice import _check_reference, _check_rng

AT_LIMITS: dict[str, Any] = {
    "raw_error": 0.0,
    "norm_error": 2e-7,
    "probability_error": 2e-6,
    "token_match": True,
    "selected_id_match": True,
    "confidence_error": 2e-6,
    "token_visits": 2048,
    "tokenizations": 12,
}


def _expect_acceptance(check: Callable[..., object], **inputs: Any) -> None:
    # A returned refusal would be ignored by the recorder, which requires an exception.
    if check(**inputs) is not None:
        pytest.fail("approval guard must return None on success")


def test_reference_accepts_inclusive_limits():
    _expect_acceptance(_check_reference, **AT_LIMITS)


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("raw_error", 1e-12),
        ("norm_error", 2.01e-7),
        ("probability_error", 2.01e-6),
        ("token_match", False),
        ("selected_id_match", False),
        ("confidence_error", 2.01e-6),
        ("token_visits", 2049),
        ("tokenizations", 13),
        ("norm_error", float("nan")),
    ],
)
def test_reference_refuses_single_mismatch(field, invalid):
    with pytest.raises(AssertionError):
        _check_reference(**{**AT_LIMITS, field: invalid})


def test_unchanged_rng_is_accepted():
    _expect_acceptance(_check_rng, unchanged=True)


def test_changed_rng_is_refused():
    with pytest.raises(AssertionError):
        _check_rng(False)
