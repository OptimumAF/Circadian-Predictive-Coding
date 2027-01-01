"""Only the tracked register is live. All file probes use private pytest literals."""

from hashlib import sha256
import os
from pathlib import Path
import stat
from types import SimpleNamespace

import pytest

from scripts import check_p63_saved_identities as check


REGISTER = (
    Path(__file__).absolute().parents[1]
    / "constraints"
    / "published-run-environments-2026-10-06.publications.json"
)
FAMILIES = (
    "p63-gating-pilot",
    "p63-replay-factor-pilot",
    "p63-sleep-factor-preflight",
    "p63-sleep-factor-development",
    "p63-schedule-factor-preflight",
    "p63-schedule-factor-development",
    "p63-combined-factor-preflight",
    "p63-combined-factor-development",
    "p63-parent-factor-preflight",
    "p63-parent-factor-development",
)
NAMES = tuple(
    f"artifacts/runs/{family}{suffix}/{family[4:]}.{role}.json"
    for family in FAMILIES
    for suffix in ("-repeat", "")
    for role in ("audit", "request", "result")
)
# The projection label is synthetic under tmp_path. Invalid JSON, NUL, CRLF
# and a non-UTF-8 octet must reach SHA-256 unchanged.
RAW = b"\xff\x00\r\nx"
DIGEST = sha256(RAW).hexdigest()


@pytest.fixture(scope="module")
def plan():
    assert check.REGISTER == REGISTER
    return check.load_register()


def test_should_bind_the_ten_ordered_six_member_families_to_the_frozen_register(plan):
    assert check.REGISTER_BLOB == "5e60a55791f8ad21e1687b1468428e2687cb29c2"
    assert check.FAMILIES == FAMILIES
    assert tuple(plan) == NAMES and len(plan) == 60
    for offset in range(0, 60, 6):
        # Repeat results agree, but each run has a separate request and audit.
        repeat = [plan[name] for name in NAMES[offset : offset + 3]]
        original = [plan[name] for name in NAMES[offset + 3 : offset + 6]]
        assert [a == b for a, b in zip(repeat, original, strict=True)] == [False, False, True]
    assert sum(size for size, _ in plan.values()) == check.MAX_BYTES == 34_378_143
    assert max(size for size, _ in plan.values()) == check.MAX_FILE_BYTES == 4_922_095
    assert plan[NAMES[0]] == (
        405,
        "f8747696884dcba410429ac0e6ef52c3966f7133c5826923834856f537d547b5",
    )
    assert plan[NAMES[-1]] == (
        3_242_560,
        "7f76e793eaf123b30116f57d68aa755962d63a56e4bba4b29703ae37b16e2040",
    )


def test_should_refuse_a_changed_git_pin_before_any_body_or_success_output(
    tmp_path, monkeypatch, capsys
):
    assert check.REGISTER == REGISTER
    monkeypatch.setattr(check, "REGISTER_BLOB", "0" * 40)
    monkeypatch.setattr(check, "_verify_file", _unexpected_access)
    assert check.main(["--runs-dir", str(tmp_path)]) == 1
    output = capsys.readouterr()
    assert not output.out and "register changed" in output.err
    assert str(tmp_path) not in output.err


def _unexpected_access(*_args):
    pytest.fail("file access before admission")


@pytest.mark.parametrize("damage", ["order", "outside", "aggregate", "individual"])
def test_should_refuse_a_changed_plan_before_any_file(tmp_path, monkeypatch, plan, damage):
    records = plan.copy()
    key = NAMES[0]
    size, digest = records[key]
    if damage == "order":
        first = records.pop(key)
        records[key] = first
    elif damage == "outside":
        records[key.replace("-repeat/", "/../")] = records.pop(key)
    elif damage == "aggregate":
        records[key] = (size - 1, digest)
    else:
        largest = max(records, key=lambda name: records[name][0])
        records[largest] = (records[largest][0] + 1, records[largest][1])
        records[key] = (size - 1, digest)

    monkeypatch.setattr(check, "load_register", lambda: records)
    monkeypatch.setattr(check, "_verify_file", _unexpected_access)
    with pytest.raises(check.VerificationError):
        check.verify(tmp_path)


def _invented_file(root):
    path = root / "p63-gating-pilot-repeat" / "gating-pilot.audit.json"
    path.parent.mkdir()
    path.write_bytes(RAW)
    return path


class _FilePorts:
    """Keep syscall substitutions local to the checker, including on refusal."""

    def __init__(self, **overrides):
        vars(self).update(overrides)

    def __getattr__(self, name):
        return getattr(os, name)


def _changed(info, **changes):
    fields = {name: getattr(info, name) for name in dir(info) if name.startswith("st_")}
    return SimpleNamespace(**(fields | changes))


def test_should_hash_only_the_declared_raw_bytes_across_short_reads(monkeypatch, tmp_path):
    path = _invented_file(tmp_path)
    requests = []

    def partial_read(fd, limit):
        requests.append(limit)
        return os.read(fd, min(2, limit))

    monkeypatch.setattr(check, "os", _FilePorts(read=partial_read))
    check._verify_file(tmp_path, NAMES[0], len(RAW), DIGEST)
    assert requests == [5, 3, 1]
    assert path.stat().st_size == len(RAW)


@pytest.mark.parametrize("fault", ["missing", "directory", "long", "digest"])
def test_should_refuse_wrong_type_size_or_digest_without_leaking_a_private_root(
    fault, tmp_path, monkeypatch
):
    path = tmp_path / "p63-gating-pilot-repeat" / "gating-pilot.audit.json"
    path.parent.mkdir()
    if fault == "directory":
        path.mkdir()
    elif fault != "missing":
        path.write_bytes(RAW + b"!" if fault == "long" else b"abcde")

    if fault != "digest":
        monkeypatch.setattr(check, "os", _FilePorts(open=_unexpected_access))
    with pytest.raises(check.VerificationError) as error:
        check._verify_file(tmp_path, NAMES[0], len(RAW), DIGEST)
    assert str(tmp_path) not in str(error.value)


@pytest.mark.parametrize("fault", ["leaf", "parent", "reparse", "hardlink"])
def test_should_refuse_linked_paths_before_opening_any_body(monkeypatch, tmp_path, fault):
    path = _invented_file(tmp_path)

    def inspect(candidate):
        info = os.lstat(candidate)
        if candidate != (path.parent if fault == "parent" else path):
            return info
        if fault == "reparse":
            return _changed(info, st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT)
        if fault == "hardlink":
            return _changed(info, st_nlink=2)
        return _changed(info, st_mode=stat.S_IFLNK | 0o777)

    monkeypatch.setattr(check, "os", _FilePorts(lstat=inspect, open=_unexpected_access))
    with pytest.raises(check.VerificationError):
        check._verify_file(tmp_path, NAMES[0], len(RAW), DIGEST)


@pytest.mark.parametrize("fault", ["swapped", "eof", "changed"])
def test_should_close_on_descriptor_mismatch_short_read_or_change(monkeypatch, tmp_path, fault):
    _invented_file(tmp_path)
    reads: list[int] = []
    closed: list[int] = []

    def descriptor(fd):
        info = os.fstat(fd)
        if fault == "swapped":
            return _changed(info, st_ino=info.st_ino + 1)
        if reads and fault == "changed":
            return _changed(info, st_mtime_ns=info.st_mtime_ns + 1)
        return info

    def read(fd, limit):
        reads.append(limit)
        return b"" if fault == "eof" else os.read(fd, limit)

    def close(fd):
        os.close(fd)
        closed.append(fd)

    monkeypatch.setattr(check, "os", _FilePorts(fstat=descriptor, read=read, close=close))
    with pytest.raises(check.VerificationError):
        check._verify_file(tmp_path, NAMES[0], len(RAW), DIGEST)
    assert reads == ([] if fault == "swapped" else [len(RAW)])
    assert len(closed) == 1
