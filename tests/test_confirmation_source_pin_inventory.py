"""Synthetic checkout checks for the source-only P6.7 inventory."""

import ast
import json
from types import SimpleNamespace
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

import pytest

from scripts import inspect_confirmation_source_pins as audit


ROW = "src/app/static_only.py"
COPY = audit.ARCHIVE + ROW + ".txt"
SAVED = "tools/pytest_recorded_drivers/" + COPY
ORIGINAL = b"raise AssertionError('a declared file was executed')\r\n"
PIN = sha256(ORIGINAL).hexdigest()


def write(root: Path, name: str, payload: bytes) -> None:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


@pytest.fixture
def tree(tmp_path: Path) -> tuple[Path, set[str]]:
    for name, payload in {
        audit.TRAINER: f"EXTRA_SOURCE_SHA256 = {{'{ROW}': '{PIN}'}}\nraise SystemExit(7)\n".encode(),
        audit.SCORER: (
            f"PRIOR_SOURCE_SHA256 = {{'{ROW}': '{PIN}'}}\n"
            f"ADDITIONAL_SOURCE_SHA256 = {{'src/core/exact.py': '{PIN}'}}\n"
            "DYNAMIC = open('outside').read()\n"
        ).encode(),
        ROW: ORIGINAL.replace(b"\r\n", b"\n"),
        "src/core/exact.py": ORIGINAL,
        audit.MANIFEST: f"{PIN}  ignored/driver.py\n{PIN}  {COPY}\n".encode(),
        SAVED: ORIGINAL,
    }.items():
        write(tmp_path, name, payload)
    return tmp_path, {
        p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file()
    }


def test_reports_each_live_mismatch_without_executing_or_installing_the_historical_copy(tree):
    root, indexed = tree
    before = {name: (root / name).read_bytes() for name in indexed}
    report = audit.inventory(root, indexed)
    assert report == audit.inventory(root, indexed)
    assert report["execution_authorized"] is False and report["unique_paths"] == 2
    assert report["groups"]["training_extra"] == {
        "declared": 1,
        "same": 0,
        "changed": 1,
        "missing": 0,
    }
    assert report["groups"]["scoring_prior"] == report["groups"]["training_extra"]
    assert report["groups"]["scoring_additional"]["same"] == 1
    row, clean = report["sources"]
    assert report["checkout_differences"] == [ROW]
    assert row["path"] == ROW and not row["conflicting_pins"]
    assert row["checkout_sha256"] == sha256(before[ROW]).hexdigest() != PIN
    assert row["archive"]["file_sha256"] == row["archive"]["manifest_sha256"] == PIN
    assert row["archive"]["matches_manifest"] and all(row["archive"]["matches_pins"].values())
    assert clean["archive"] is None
    assert {
        p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()
    } == before


def test_counts_missing_and_conflicting_evidence_without_falling_back(tree):
    root, indexed = tree
    changed = (root / audit.TRAINER).read_bytes().replace(PIN.encode(), b"f" * 64)
    write(root, audit.TRAINER, changed)
    (root / ROW).unlink()
    report = audit.inventory(root, indexed)
    row = report["sources"][0]
    assert row["conflicting_pins"] and row["checkout_sha256"] is None
    assert row["archive"]["matches_pins"] == {"training_extra": False, "scoring_prior": True}
    assert report["groups"]["training_extra"]["missing"] == 1
    assert report["groups"]["scoring_prior"]["missing"] == 1


@pytest.mark.parametrize(
    "change", ["missing", "untracked", "wrong_bytes", "wrong_manifest", "missing_entry"]
)
def test_distinguishes_missing_or_inconsistent_archived_bytes_from_live_files(tree, change):
    root, indexed = tree
    if change == "missing":
        (root / SAVED).unlink()
    elif change == "untracked":
        indexed.remove(SAVED)
    elif change == "wrong_bytes":
        write(root, SAVED, b"incorrect copy")
    elif change == "wrong_manifest":
        write(root, audit.MANIFEST, ("0" * 64 + "  " + COPY + "\n").encode())
    else:
        write(root, audit.MANIFEST, b"")
    info = audit.inventory(root, indexed)["sources"][0]["archive"]
    assert not info["matches_manifest"]
    assert (info["file_sha256"] is None) == (change in {"missing", "untracked"})
    assert info["matches_pins"]["scoring_prior"] == (change in {"wrong_manifest", "missing_entry"})


@pytest.mark.parametrize(
    "assignment",
    [
        "{}",
        "{'src/app/test.py':make_digest()}",
        "dict()",
        "{**dynamic}",
        "{'src/app/test.py':'bad'}",
        f"{{'{ROW}':'{PIN}','{ROW}':'{PIN}'}}",
        f"{{'{ROW}':'{PIN}'}}\nEXTRA_SOURCE_SHA256 = {{}}",
    ],
)
def test_refuses_unsupported_or_repeated_literal_declarations(tree, assignment):
    root, indexed = tree
    write(root, audit.TRAINER, f"EXTRA_SOURCE_SHA256={assignment}\n".encode())
    with pytest.raises(ValueError):
        audit.inventory(root, indexed)


@pytest.mark.parametrize(
    "name",
    [
        "../outside.py",
        "src/app/../other.py",
        "D:/else.py",
        "src\\app\\x.py",
        "src/app/x.py:stream",
        "artifacts/runs/example.py",
        "src/app/data.json",
    ],
)
def test_refuses_noncanonical_or_non_source_names_before_opening_them(tree, name):
    root, indexed = tree
    write(root, audit.TRAINER, ("EXTRA_SOURCE_SHA256=" + repr({name: PIN})).encode())
    with pytest.raises(ValueError, match="canonical"):
        audit.inventory(root, indexed | {name})


def test_refuses_duplicate_driver_keys_and_unrecognized_sources(tree):
    root, indexed = tree
    line = f"{PIN}  {COPY}\n"
    write(root, audit.MANIFEST, (line * 2).encode())
    with pytest.raises(ValueError, match="duplicate"):
        audit.inventory(root, indexed)
    write(root, audit.MANIFEST, (line.replace(ROW, "scripts/other.py")).encode())
    with pytest.raises(ValueError, match="outside"):
        audit.inventory(root, indexed)


def test_recorded_authority_is_absent_even_if_all_bytes_match(tree):
    root, indexed = tree
    write(root, ROW, ORIGINAL)
    report = audit.inventory(root, indexed)
    assert report["checkout_differences"] == []
    assert all(counts["same"] == counts["declared"] for counts in report["groups"].values())
    assert report["execution_authorized"] is False


def test_index_excludes_symlinks_unmerged_stages_and_untracked_files(monkeypatch, tmp_path):
    def read_index(argv, **kwargs):
        assert argv[0] == "git" and "ls-files" in argv and kwargs["cwd"] == tmp_path
        assert "--stage" in argv and "--no-optional-locks" in argv
        return subprocess.CompletedProcess(
            argv, 0, b"100644 ab 0\tplain.py\x00120777 cd 0\tlink.py\x00100644 ef 2\tconflict.py\0"
        )

    monkeypatch.setattr(audit.subprocess, "run", read_index)
    assert audit._tracked(tmp_path) == {"plain.py"}


def test_script_has_no_project_imports():
    assert audit.__file__
    for node in ast.walk(ast.parse(Path(audit.__file__).read_bytes())):
        if isinstance(node, ast.ImportFrom):
            assert node.module and node.module.split(".")[0] not in {
                "src",
                "scripts",
                "tests",
                "tools",
            }
        elif isinstance(node, ast.Import):
            assert all(
                name.name.split(".")[0] not in {"src", "scripts", "tests", "tools"}
                for name in node.names
            )


def test_main_reports_drift_without_an_execution_verdict(tree, monkeypatch, capsys):
    root, indexed = tree
    monkeypatch.setattr(
        audit, "__file__", str(root / "scripts/inspect_confirmation_source_pins.py")
    )
    monkeypatch.setattr(audit, "_tracked", lambda checkout: indexed)
    monkeypatch.setattr(sys, "argv", ["inspect_confirmation_source_pins.py"])
    assert audit.main() == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["checkout_differences"] == [ROW]
    assert not receipt["execution_authorized"]
    indexed.remove(audit.MANIFEST)
    assert audit.main() == 2
    failed = capsys.readouterr()
    assert failed.out == "" and "untracked declaration" in failed.err


def test_does_not_follow_a_linked_directory(tree, monkeypatch):
    root, indexed = tree
    real = Path.lstat

    def lstat(path):
        if path == root / "src/app":
            return SimpleNamespace(st_mode=0o120777)
        return real(path)

    monkeypatch.setattr(Path, "lstat", lstat)
    with pytest.raises(ValueError, match="linked source path"):
        audit.inventory(root, indexed)
