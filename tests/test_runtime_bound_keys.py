"""Offline controls for literal string keys in passive bound dictionaries."""

import pytest

from src.core.runtime_record_schema import RuntimeSchemaBindings
from src.core.runtime_value_schema import _remember_bound_string_key, validate_runtime_bound


def test_repeated_string_key_is_refused_even_when_values_are_ordered() -> None:
    rows = [
        [["str", "'A'"], ["int", "1"]],
        [["str", "'A'"], ["int", "2"]],
    ]
    with pytest.raises(ValueError) as denial:
        validate_runtime_bound(["dict", 1024, rows], RuntimeSchemaBindings(), "bound")
    assert str(denial.value) == "runtime payload bound duplicate bound string key"


def test_distinct_string_keys_are_kept_separate() -> None:
    seen: set[str] = set()
    _remember_bound_string_key(["str", "'A'"], seen, "bound")
    _remember_bound_string_key(["str", "'a'"], seen, "bound")
    assert seen == {"'A'", "'a'"}
