"""Compare detached model snapshots and reports, including array and tensor leaves.

This comparison checks exact values and types. Ownership and authorization are
separate checks at the call site.
"""

from dataclasses import fields, is_dataclass
from typing import Any

import numpy as np


def _same_value(left: Any, right: Any) -> bool:
    """Exact owned-state values, including native Torch tensors without importing Torch."""
    kind = type(left)
    if kind is not type(right):
        return False
    # Reports are mostly built-in containers. Traverse them before reflective
    # dispatch, but never treat shared containers or opaque values as equal.
    if kind is dict:
        if left.keys() != right.keys():
            return False
        for key, value in left.items():
            expected = right[key]
            # Deepcopy shares immutable leaves. Floats still need comparison
            # because even an identical NaN must fail the evidence check.
            if value is expected and (
                type(value) is str or type(value) is int or type(value) is bool or value is None
            ):
                continue
            if not _same_value(value, expected):
                return False
        return True
    if kind is list or kind is tuple:
        if len(left) != len(right):
            return False
        # map() would mistake a nested StopIteration for normal exhaustion,
        # accepting the prefix without examining the rest of the evidence.
        try:
            for actual, expected in zip(left, right, strict=True):
                if not _same_value(actual, expected):
                    return False
        except StopIteration as exc:
            raise RuntimeError("StopIteration inside evidence comparison") from exc
        return True
    if kind is str or kind is int or kind is float or kind is bool or left is None:
        return bool(left == right)
    if type(left) is np.ndarray:
        return (
            left.dtype == right.dtype and left.shape == right.shape and np.array_equal(left, right)
        )
    if type(left).__module__ == "torch" and type(left).__name__ == "Tensor":
        return left.dtype == right.dtype and left.device == right.device and bool(left.equal(right))
    if is_dataclass(left) and not isinstance(left, type):
        return all(_same_value(getattr(left, f.name), getattr(right, f.name)) for f in fields(left))
    return False
