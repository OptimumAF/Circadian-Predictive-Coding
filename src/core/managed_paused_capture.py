"""A paused gate paired with managed records for a trusted in-process caller.

Metadata is detached. The record capture retains original references for local
validation. This pair alone cannot prove provenance or authorize restoration.
"""

from dataclasses import dataclass, field

from src.core.managed_record_state import ManagedRecordCapture
from src.core.resource_sharing import SharingSnapshot


@dataclass(frozen=True, eq=False)
class ManagedPausedCapture:
    """Keep authority objects out of generated representations and comparisons."""

    sharing: SharingSnapshot
    records: ManagedRecordCapture = field(repr=False)
