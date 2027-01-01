"""Negative-only structural control for one impossible encoded object relationship."""

import pytest

from src.core.runtime_record_schema import RuntimeSchemaBindings
from src.core.runtime_value_schema import validate_runtime_bound


def test_opaque_reference_must_repeat_the_bound_object_id() -> None:
    with pytest.raises(ValueError) as denial:
        validate_runtime_bound(
            ["opaque", 1024, ["opaque", 2048, 4096]],
            RuntimeSchemaBindings(),
            "bound",
        )
    assert str(denial.value) == "runtime payload bound opaque reference object ID differs"
