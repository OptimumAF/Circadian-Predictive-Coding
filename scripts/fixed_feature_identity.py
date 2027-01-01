"""Identify a fixed synthetic CPU view and verify detached copies of its feature bank.

The caller owns the fixture architecture and preprocessing contract. Only registered
tensor state and the supplied view are visible here. No model is run or loaded.
"""

from dataclasses import dataclass
from hashlib import sha256
import json
from typing import Any

from src.app.matched_head_benchmark import FeatureBatches, _hash_batches, _hash_named_tensors
from src.shared.torch_runtime import require_torch


@dataclass(frozen=True)
class View:
    role: str
    preprocessing: str
    augmentation: str
    seed: int

    def __post_init__(self) -> None:
        if type(self.role) is not str or self.role not in ("train", "guard", "validation"):
            raise ValueError("Expected a train, guard or validation view")
        if type(self.preprocessing) is not str or not self.preprocessing.strip():
            raise ValueError("A fixed preprocessing identity is required")
        if type(self.augmentation) is not str or self.augmentation != "none":
            raise ValueError("Online augmentation prevents fixed feature reuse")
        if type(self.seed) is not int or not 0 <= self.seed < 2**64:
            raise ValueError("A fixed unsigned 64-bit seed is required")


def _check_tensor(torch: Any, tensor: Any) -> None:
    if (
        not isinstance(tensor, torch.Tensor)
        or tensor.device.type != "cpu"
        or tensor.layout != torch.strided
        or tensor.requires_grad
    ):
        raise ValueError("Only dense detached CPU tensors are eligible")
    if not torch.isfinite(tensor).all():
        raise ValueError("Tensor values must be finite")


def _check_batches(torch: Any, batches: FeatureBatches, rank: int) -> None:
    if type(batches) is not tuple or not batches:
        raise ValueError("Expected a nonempty tuple of fixed batches")
    for pair in batches:
        if type(pair) is not tuple or len(pair) != 2:
            raise ValueError("Each fixed batch must contain values and labels")
        values, labels = pair
        _check_tensor(torch, values)
        _check_tensor(torch, labels)
        if values.ndim != rank or not values.numel() or values.dtype != torch.float32:
            raise ValueError("Expected nonempty float32 fixture values")
        if labels.dtype != torch.long or labels.shape != (len(values),) or (labels < 0).any():
            raise ValueError("Expected one nonnegative integer label per example")


def identity(backbone: Any, batches: FeatureBatches, view: View) -> str:
    """Bind the frozen fixture state to the ordered inputs and their declared origin."""
    torch = require_torch()
    if type(view) is not View:
        raise ValueError("Expected a fixed view")
    view.__post_init__()
    if not isinstance(backbone, torch.nn.Module) or any(m.training for m in backbone.modules()):
        raise ValueError("Every backbone module must be in evaluation mode")
    parameters = tuple(backbone.named_parameters())
    buffers = tuple(backbone.named_buffers())
    for _, tensor in (*parameters, *buffers):
        _check_tensor(torch, tensor)
    _check_batches(torch, batches, rank=4)
    # Separate namespaces distinguish a buffer from an identically named parameter.
    key = (
        "synthetic-fixed-view-v1",
        view.role,
        view.preprocessing,
        view.augmentation,
        view.seed,
        _hash_named_tensors(parameters),
        _hash_named_tensors(buffers),
        _hash_batches(batches),
    )
    return sha256(json.dumps(key, separators=(",", ":")).encode()).hexdigest()


def checked_bank(bank: FeatureBatches, expected_digest: str) -> FeatureBatches:
    """Return independent consumer storage after verifying the snapshot to be used."""
    _check_batches(require_torch(), bank, rank=2)
    snapshot = tuple((features.clone(), labels.clone()) for features, labels in bank)
    if _hash_batches(snapshot) != expected_digest:
        raise ValueError("Feature bank digest mismatch")
    return snapshot
