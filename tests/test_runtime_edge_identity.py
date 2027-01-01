"""Offline refusals for executable object identities in one V1 traversal."""

import pytest

from src.core.runtime_record_schema import RuntimeSchemaBindings
from src.core.runtime_value_schema import validate_runtime_edge, validate_runtime_members


def _reject_repeated_id(edge: list) -> None:
    with pytest.raises(ValueError) as denial:
        validate_runtime_edge(edge, RuntimeSchemaBindings(), "edge")
    assert str(denial.value) == "runtime payload edge duplicate executable object ID"


def test_two_positions_cannot_repeat_one_executable_object() -> None:
    children = [
        [["int", 0], ["function", 2048]],
        [["int", 1], ["function", 2048]],
    ]
    _reject_repeated_id(["list", 1024, children])


def test_an_accessor_cannot_revisit_its_own_ancestor() -> None:
    _reject_repeated_id(["staticmethod", 1024, [["staticmethod", 1024, [None]]]])


def test_descriptor_and_container_branches_share_one_seen_set() -> None:
    getter = ["function", 2048]
    other = ["tuple", 3072, [[["int", 0], ["function", 2048]]]]
    _reject_repeated_id(["property", 1024, [getter, other, None]])


def test_independent_member_aliases_still_reach_the_member_order_refusal() -> None:
    # Each member starts fresh. Only the outer order makes these rows invalid.
    rows = [
        [["str", "b"], ["function", 1024]],
        [["str", "a"], ["function", 1024]],
    ]
    with pytest.raises(ValueError) as denial:
        validate_runtime_members(rows, RuntimeSchemaBindings(), "members")
    assert str(denial.value) == "runtime payload members member order differs"
