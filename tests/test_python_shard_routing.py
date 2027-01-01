"""Synthetic routing controls. The two separately admitted modules stay inert."""

from hashlib import sha256
from pathlib import Path

import pytest

from tools.route_python_shards import PROSPECTIVE_ONLY, route_files

GRAPH = b"tests/test_reward_graph_cuts.py"
MOMENTUM = b"tests/test_truncated_reward_momentum.py"
LITERAL = b"@pytest.mark.prospective_native\ndef test_future():\n    pass\n"


@pytest.fixture
def inventory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> bytes:
    monkeypatch.chdir(tmp_path)
    Path("tests").mkdir()
    assert set(PROSPECTIVE_ONLY) == {GRAPH, MOMENTUM}
    for path in (GRAPH, MOMENTUM):
        Path(path.decode()).write_bytes(LITERAL)
        monkeypatch.setitem(PROSPECTIVE_ONLY, path, sha256(LITERAL).hexdigest())
    return GRAPH + b"\0" + MOMENTUM + b"\0"


def test_only_reviewed_slots_are_empty_and_other_paths_keep_their_indices(inventory):
    before = b"tests/sub/test_reward_graph_cuts.py\0tests/test_a file.py\0"
    after = b"tests/test_truncated_reward_momentum_extra.py\0tests/test_z\nz.py\0"
    assert route_files(before + inventory + after) == before + b"\0\0" + after


@pytest.mark.parametrize("path", [GRAPH, MOMENTUM])
def test_accepts_checkout_line_endings_but_refuses_new_ordinary_cases(inventory, path):
    file = Path(path.decode())
    file.write_bytes(LITERAL.replace(b"\n", b"\r\n"))
    assert route_files(inventory) == b"\0\0"
    file.write_bytes(LITERAL + b"def test_ordinary():\n    pass\n")
    with pytest.raises(ValueError, match="review ordinary test eligibility"):
        route_files(inventory)


def test_refuses_marker_removal_and_missing_source(inventory):
    file = Path(GRAPH.decode())
    file.write_bytes(LITERAL.split(b"\n", 1)[1])
    with pytest.raises(ValueError, match="review ordinary test eligibility"):
        route_files(inventory)
    file.unlink()
    with pytest.raises(FileNotFoundError):
        route_files(inventory)


def test_refuses_stale_or_malformed_inventory(inventory):
    with pytest.raises(ValueError, match="missing prospective-only"):
        route_files(GRAPH + b"\0")
    with pytest.raises(ValueError, match="missing final NUL"):
        route_files(inventory[:-1])
    for suffix in (b"\0", GRAPH + b"\0", b"tests/test_other.py\0tests/test_other.py\0"):
        with pytest.raises(ValueError, match="empty or duplicate"):
            route_files(inventory + suffix)
