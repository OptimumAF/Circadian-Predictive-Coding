"""Binary scoring inputs after the application releases a shared evaluation role.

Properties describe an existing pair of arrays. This port cannot open a
source, release labels, train, or select a checkpoint. Its shape alone
cannot establish that the caller completed preflight or authorized access.
"""

from typing import Protocol

import numpy as np
from numpy.typing import NDArray


class AssessmentBatch(Protocol):
    """Features and binary targets for scoring one already released batch."""

    @property
    def input(self) -> NDArray[np.float64]: ...

    @property
    def target(self) -> NDArray[np.float64]: ...
