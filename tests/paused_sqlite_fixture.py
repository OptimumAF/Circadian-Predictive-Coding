"""One invented retained graph and independent witnesses per private SQLite case."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from test_coupled_composite_codec import LIMITS
from test_coupled_managed_composite_capture import (
    forbid_operations,
    graph_factory as graph_factory,
)
from test_paused_gate_recovery import Host, Registration
from test_retained_paused_graph_integration import (
    BIND,
    PREPAID,
    _bind_installed_graph,
    _expected_handoff,
    _expected_manifest,
    _fresh_authority,
)

from src.adapters.retained_paused_gate import RetainedPausedGate
from src.app.resource_sharing import ServingPriorityGate
from src.core.recovery_authority import AuthorityRecord
from src.core.recovery_observation import RecoveryProcessIdentity
from src.infra.sqlite_recovery_journal import SqliteRecoveryJournal

_IDENTITIES = {
    1: ((10, 100), (20, 200), (30, 300)),
    2: ((11, 101), (21, 201), (31, 301)),
    3: ((12, 102), (22, 202), (32, 302)),
}


@dataclass(frozen=True)
class InstalledLane:
    bridge: RetainedPausedGate
    gate: ServingPriorityGate
    mutex: object
    probe: Callable[[], bool]
    charged: int
    source: dict[str, Any]
    digest: str
    host: Host
    anchor: Registration
    worker: Registration
    replacement: Registration
    initial: AuthorityRecord
    receipt: AuthorityRecord
    handoff: AuthorityRecord
    paid: AuthorityRecord
    path: Path
    journal: SqliteRecoveryJournal


def installed_lane(
    tmp_path: Path,
    graph_factory: Callable[[], dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
    index: int,
) -> InstalledLane:
    """Derive all expected authority records before opening the new journal."""
    if type(index) is not int or index not in _IDENTITIES:
        raise ValueError("expected a declared SQLite control index")
    anchor, worker, replacement = (
        Registration(RecoveryProcessIdentity(*pair)) for pair in _IDENTITIES[index]
    )
    host = Host(anchor.identity)
    assert PREPAID.copied_bytes == 589_968 and LIMITS.max_encoded_bytes + 144 == BIND

    source = graph_factory()
    forbid_operations(monkeypatch)
    bridge, gate, mutex, probe, charged, digest = _bind_installed_graph(source, anchor, worker)
    initial, receipt = _fresh_authority(bridge.manifest, host, anchor, worker)
    assert initial.metadata.manifest == _expected_manifest(digest, bridge.manifest.lifecycle_sha256)
    handoff, paid = _expected_handoff(receipt, replacement)

    path = tmp_path / f"paused-{index}.sqlite"
    journal = SqliteRecoveryJournal.create(path, initial)
    return InstalledLane(
        bridge=bridge,
        gate=gate,
        mutex=mutex,
        probe=probe,
        charged=charged,
        source=source,
        digest=digest,
        host=host,
        anchor=anchor,
        worker=worker,
        replacement=replacement,
        initial=initial,
        receipt=receipt,
        handoff=handoff,
        paid=paid,
        path=path,
        journal=journal,
    )
