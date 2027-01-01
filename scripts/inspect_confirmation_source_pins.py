"""Inventory explicit historical confirmation source pins without running their readers.

Reads trusted checkout source declarations, indexed Python files and the archived
source fixtures named in the recorded-driver manifest. Emits deterministic JSON
to stdout. The inventory cannot establish runtime compatibility or admit work.
"""

import argparse
import ast
from hashlib import file_digest
import json
from pathlib import Path
import re
import stat
import subprocess
import sys
from typing import Any

TRAINER = "scripts/run_p67_confirmation_training.py"
SCORER = "src/infra/continual_confirmation_scoring_bindings.py"
DRIVERS = "tools/pytest_recorded_drivers"
ARCHIVE = "artifacts/runs/frozen-confirmation-sources/"
MANIFEST = f"{DRIVERS}/SHA256SUMS"
SOURCE_NAME = re.compile(r"(?:scripts|src(?:/(?:app|core|infra|shared))?)/[a-z_][a-z0-9_]*\.py")
DIGEST = re.compile("[a-f0-9]{64}")


def _tracked(root: Path) -> set[str]:
    """Limit checkout reads to ordinary indexed paths. No history or ignored outputs."""
    index = subprocess.run(
        [
            "git",
            "--no-optional-locks",
            "-c",
            "core.fsmonitor=false",
            "ls-files",
            "--stage",
            "-z",
            "--",
            "src",
            "scripts",
            MANIFEST,
            DRIVERS + "/" + ARCHIVE,
        ],
        cwd=root,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=10,
    )
    return {
        record.partition(b"\t")[2].decode("utf-8")
        for record in index.stdout.split(b"\0")
        if record.startswith((b"100644 ", b"100755 "))
        and record.partition(b"\t")[0].endswith(b" 0")
    }


def _file(root: Path, indexed: set[str], name: str) -> Path | None:
    if name not in indexed:
        return None
    path = root
    for part in name.split("/"):
        path /= part
        try:
            info = path.lstat()
        except FileNotFoundError:
            return None
        if stat.S_ISLNK(info.st_mode) or (
            getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        ):
            raise ValueError(f"linked source path refused: {name}")
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"expected regular source file: {name}")
    return path


def _required(root: Path, indexed: set[str], name: str) -> Path:
    path = _file(root, indexed, name)
    if path is None:
        raise ValueError(f"missing or untracked declaration: {name}")
    return path


def _name(value: object) -> str:
    if not isinstance(value, str) or not SOURCE_NAME.fullmatch(value):
        raise ValueError("expected a canonical Python source under src or scripts")
    return value


def _pin(output: dict[str, str], name: str, digest: object) -> None:
    if name in output or not isinstance(digest, str) or not DIGEST.fullmatch(digest):
        raise ValueError(f"duplicate or malformed source pin: {name}")
    output[name] = digest


def _pins(tree: ast.Module, name: str) -> dict[str, str]:
    # Do not literal_eval a whole dict: that discards evidence of repeated keys.
    writes = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Name)
        and node.id == name
        and isinstance(node.ctx, (ast.Store, ast.Del))
    ]
    declarations = [
        item.value
        for item in tree.body
        if isinstance(item, ast.Assign)
        and len(item.targets) == 1
        and isinstance(item.targets[0], ast.Name)
        and item.targets[0].id == name
    ]
    if len(writes) != 1 or len(declarations) != 1 or not isinstance(declarations[0], ast.Dict):
        raise ValueError(f"expected one literal source map: {name}")
    pins: dict[str, str] = {}
    for key, value in zip(declarations[0].keys, declarations[0].values, strict=True):
        if not isinstance(key, ast.Constant) or not isinstance(value, ast.Constant):
            raise ValueError(f"expected literal path and digest in {name}")
        _pin(pins, _name(key.value), value.value)
    if not pins:
        raise ValueError(f"empty source map: {name}")
    return pins


def _archive_pins(manifest: Path) -> dict[str, str]:
    pins: dict[str, str] = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if ARCHIVE not in line:
            continue
        digest, _, relative = line.partition("  " + ARCHIVE)
        if not relative.endswith(".py.txt"):
            raise ValueError("malformed frozen-source manifest entry")
        _pin(pins, _name(relative.removesuffix(".txt")), digest)
    return pins


def _digest(path: Path | None) -> str | None:
    if path is None:
        return None
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def inventory(root: Path, indexed: set[str]) -> dict[str, Any]:
    """Record individual live and archive identities without remapping any path."""
    training = ast.parse(_required(root, indexed, TRAINER).read_text(encoding="utf-8-sig"))
    scoring = ast.parse(_required(root, indexed, SCORER).read_text(encoding="utf-8-sig"))
    groups = {
        "training_extra": _pins(training, "EXTRA_SOURCE_SHA256"),
        "scoring_prior": _pins(scoring, "PRIOR_SOURCE_SHA256"),
        "scoring_additional": _pins(scoring, "ADDITIONAL_SOURCE_SHA256"),
    }
    archived = _archive_pins(_required(root, indexed, MANIFEST))
    names = set().union(*groups.values())
    if archived.keys() - names:
        raise ValueError("archived source falls outside the explicit maps")

    counts = {
        key: dict(declared=len(pins), same=0, changed=0, missing=0) for key, pins in groups.items()
    }
    rows = []
    differences = []
    for name in sorted(names):
        live = _digest(_file(root, indexed, name))
        expected = {key: pins[name] for key, pins in groups.items() if name in pins}
        if any(live != pin for pin in expected.values()):
            differences.append(name)
        for group, pin in expected.items():
            status = "missing" if live is None else "same" if live == pin else "changed"
            counts[group][status] += 1
        row: dict[str, Any] = {
            "path": name,
            "expected_sha256": expected,
            "checkout_sha256": live,
            "conflicting_pins": len(set(expected.values())) > 1,
            "archive": None,
        }
        archived_name = f"{DRIVERS}/{ARCHIVE}{name}.txt"
        if name in archived or archived_name in indexed:
            archive = _digest(_file(root, indexed, archived_name))
            row["archive"] = {
                "manifest_sha256": archived.get(name),
                "file_sha256": archive,
                "matches_manifest": archive is not None and archive == archived.get(name),
                "matches_pins": {group: archive == pin for group, pin in expected.items()},
            }
        rows.append(row)
    return {
        "scope": "explicit_source_pins_only",
        "execution_authorized": False,
        "uninspected": ["training_scope", "family_sources", "request_bound_sources", "run_records"],
        "groups": counts,
        "unique_paths": len(rows),
        "checkout_differences": differences,
        "sources": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    try:
        report = inventory(root, _tracked(root))
    except (OSError, ValueError, SyntaxError, subprocess.SubprocessError) as error:
        print(f"source inventory unavailable: {error}", file=sys.stderr)
        return 2
    print(json.dumps(report, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
