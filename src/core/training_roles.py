"""Training inputs and declared split hashes supplied by a phase owner.

Read-only properties let a frozen dataset implement this port directly. The
contract has no method for opening held-out arrays or releasing their labels.
The caller retains ownership of the arrays and enforces the release schedule.
"""

from collections.abc import Mapping
from typing import Protocol

import numpy as np
from numpy.typing import NDArray


class TrainingBatch(Protocol):
    """Features and targets for a binary full-batch update."""

    @property
    def input(self) -> NDArray[np.float64]: ...

    @property
    def target(self) -> NDArray[np.float64]: ...


class TrainingPhase(Protocol):
    """Training rows plus the hashes needed for an unscored audit record."""

    @property
    def train(self) -> TrainingBatch: ...

    @property
    def split_hashes(self) -> Mapping[str, str]: ...


class DevelopmentIdentity(Protocol):
    """Compare declared identities without requiring any feature or label arrays.

    The phase owner declares IDs before release. Callers use only the train,
    inner_guard and outer_selection entries. A mapping describes the existing
    metadata shape. It cannot authorize or enforce access to any particular key.
    """

    @property
    def phase(self) -> str: ...

    @property
    def seed(self) -> int: ...

    @property
    def sample_ids(self) -> Mapping[str, tuple[str, ...]]: ...

    @property
    def split_hashes(self) -> Mapping[str, str]: ...


class IdentifiedTrainingPhase(DevelopmentIdentity, TrainingPhase, Protocol):
    """An identified phase with the train rows needed to assemble wake batches."""
