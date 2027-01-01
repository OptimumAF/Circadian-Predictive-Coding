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


def test_grouped_run_matches_ordinary_collection_even_after_an_early_failure(checkout, monkeypatch):
    # Record pytest's own selection after marker filtering. Terminal formatting
    # varies with pytest version and the number of quiet flags.
    with (checkout / "tests" / "conftest.py").open("a", encoding="utf-8") as hooks:
        hooks.write(
            """
def pytest_collection_finish(session):
    if session.config.option.collectonly:
        with Path("selected.txt").open("x", encoding="utf-8") as log:
            for item in session.items:
                print(item.nodeid, file=log)

def pytest_runtest_logreport(report):
    if report.when == "call" or report.skipped:
        with Path("attempted.txt").open("a", encoding="utf-8") as log:
            print(report.outcome, report.nodeid, file=log)
"""
        )
    # This new file sorts into the last group. A setup skip never enters
    # its function, so logging only inside test bodies would miss that node.
    (checkout / "tests" / "test_tail.py").write_text(
        """import pytest

@pytest.mark.parametrize(
    "value", [1, pytest.param(2, marks=pytest.mark.skip)], ids=["ok", "no backend"]
)
def test_tail(value):
    assert value == 1
""",
        encoding="utf-8",
    )
    ordinary = run_pytest(checkout, "--collect-only")
    assert ordinary.returncode == 0, ordinary.stdout + ordinary.stderr
    assert "pytest files" not in ordinary.stdout
    selected = (checkout / "selected.txt").read_text(encoding="utf-8").splitlines()
    assert len(selected) == 27 and not any("test_excluded" in node for node in selected)

    failed = "tests/nested/test_case_24.py::test_record"
    monkeypatch.setenv("FAIL_NODE", failed)
    grouped = run_pytest(checkout)
    assert grouped.returncode == pytest.ExitCode.TESTS_FAILED, grouped.stdout + grouped.stderr
    assert "pytest files 25-26 of 26" in grouped.stdout
    outcomes = (checkout / "attempted.txt").read_text(encoding="utf-8").splitlines()
    assert sorted(line.split(" ", 1)[1] for line in outcomes) == sorted(selected)
    assert [line for line in outcomes if not line.startswith("passed ")] == [
        f"failed {failed}",
        "skipped tests/test_tail.py::test_tail[no backend]",
    ]
    assert "passed tests/test_tail.py::test_tail[ok]" in outcomes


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
