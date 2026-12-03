"""The global enforcement mechanism must deny before actual mutation or execution."""

import dis
import json
import ctypes
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import pytest

from src.infra.runtime_execution_guard import _instruction_names


@pytest.mark.skipif(
    sys.platform != "win32"
    and sys.version_info[:2] == (3, 14)
    or sys.platform == "win32"
    and ctypes.sizeof(ctypes.c_void_p) != 8,
    reason="CPython 3.14 complete native guard controls require 64-bit Windows",
)
def test_should_deny_mutations_persist_after_caught_failure_and_release_actual_callbacks(
    tmp_path, record_property
):
    folder = tmp_path / "execution-guard"
    record_property("complete_runtime_artifacts", str(folder))
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-X",
            "faulthandler",
            str(Path(__file__).with_name("runtime_execution_guard_fixtures.py")),
            str(folder),
        ],
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    rows = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
    assert len(rows) == 1 and rows[0]["passed"] and rows[0]["group"] == "execution-guard"
    assert rows[0]["science_calls"] == {}
    if rows[0]["supported_interpreter"]:
        assert rows[0]["actual_complete_observations"] == 3
        assert len(rows[0]["all_control_names_and_outcomes"]) == 23
        assert all(row["passed"] for row in rows[0]["all_control_names_and_outcomes"])
        evidence = json.loads((folder / "validation.json").read_text(encoding="utf8"))
        catalog = evidence["complete_execution_catalog"]
        archive = catalog["raw_code_archive"]
        payload = (folder / archive["name"]).read_bytes()
        assert len(payload) == archive["byte_count"]
        assert sha256(payload).hexdigest() == archive["sha256"]
        pins = catalog["every_raw_code_pin"]
        assert len(pins) == catalog["actual_recursive_code_count"]
        with ZipFile(folder / archive["name"]) as contents:
            assert sorted(contents.namelist()) == sorted(pins)
            for name, identity in pins.items():
                raw = contents.read(name)
                assert len(raw) == identity["byte_count"]
                assert sha256(raw).hexdigest() == identity["sha256"]
    else:
        assert rows[0]["actual_complete_observations"] == 0


def test_should_keep_all_public_instruction_names_and_offsets() -> None:
    # Trigger EXTENDED_ARG and include branches, calls, and inline cache slots.
    body = "\n".join(f"    v{index} = {index}" for index in range(270))
    namespace: dict = {}
    exec(
        compile(
            "def f(items):\n" + body + "\n    return len(items) if items else v269",
            "<opcode-parity>",
            "exec",
        ),
        namespace,
    )
    function = namespace["f"]
    for _ in range(50):
        assert function((0, 1)) == 2
    expected = {row.offset: row.opname for row in dis.get_instructions(function)}
    assert "EXTENDED_ARG" in expected.values()
    assert _instruction_names(function.__code__) == expected
