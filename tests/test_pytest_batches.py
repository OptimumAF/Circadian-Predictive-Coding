"""Exercise the Windows full-suite launcher in a disposable miniature checkout."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows pytest launcher")


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    for name in ("PYTEST_ADDOPTS", "PYTEST_PLUGINS", "PYTEST_CURRENT_TEST"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    root = Path(__file__).resolve().parents[1]
    shutil.copy(root / "pyproject.toml", tmp_path)
    tests = tmp_path / "tests"
    tests.mkdir()
    shutil.copy(root / "tests" / "conftest.py", tests)
    nested = tests / "nested"
    nested.mkdir()
    for index in range(25):
        folder = tests if index < 24 else nested
        (folder / f"test_case_{index:02}.py").write_text(
            """import os
from pathlib import Path
import pytest

def test_record(request):
    with Path("nodes.txt").open("a") as log:
        print(request.node.nodeid, os.getpid(), file=log)
    assert request.node.nodeid != os.environ.get("FAIL_NODE")

@pytest.mark.prospective_native
def test_excluded():
    pytest.fail("project marker selection lost")
""",
            encoding="utf-8",
        )
    return tmp_path


def run_pytest(checkout, *args, console=False):
    command = (
        [Path(sys.executable).with_name("pytest.exe")]
        if console
        else [sys.executable, "-m", "pytest"]
    )
    return subprocess.run(
        [*command, *args], cwd=checkout, capture_output=True, text=True, timeout=60
    )


@pytest.mark.parametrize("fail", [False, True])
def test_full_suite_runs_every_node_once_and_propagates_failure(checkout, monkeypatch, fail):
    first = "tests/nested/test_case_24.py::test_record"
    if fail:
        monkeypatch.setenv("FAIL_NODE", first)
    result = run_pytest(checkout, "-q", console=fail)
    assert result.returncode == int(fail), result.stdout + result.stderr
    if fail:
        assert "AssertionError" in result.stdout
    rows = (checkout / "nodes.txt").read_text().splitlines()
    assert sorted(row.split()[0] for row in rows) == [
        first,
        *(f"tests/test_case_{index:02}.py::test_record" for index in range(24)),
    ]
    assert len({row.split()[1] for row in rows}) == 2


@pytest.mark.parametrize("args", [("--collect-only",), ("tests/test_case_00.py",), ()])
def test_custom_invocations_use_normal_pytest(checkout, monkeypatch, args):
    if not args:
        monkeypatch.setenv("PYTEST_ADDOPTS", "-k test_case_00")
    result = run_pytest(checkout, *args)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "pytest files" not in result.stdout
    log = checkout / "nodes.txt"
    if args == ("--collect-only",):
        assert not log.exists()
    else:
        assert log.read_text().split()[:-1] == ["tests/test_case_00.py::test_record"]
