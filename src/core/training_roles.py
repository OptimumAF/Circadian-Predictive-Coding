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
