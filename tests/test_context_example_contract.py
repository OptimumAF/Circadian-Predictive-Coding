"""Offline checks for the two documented context routes. No example data or learning."""

from contextlib import nullcontext
from pathlib import Path
import shlex
import tomllib
from unittest.mock import Mock

import pytest

from scripts import context_head_live, context_head_serving
from scripts import run_bp_ticket_serving as cli
from src.infra import context_head_example

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "src.infra.context_head_data"
SOURCE = "examples/context_head_source/source.json"


def documented_args(guide):
    body = (ROOT / "docs" / guide).read_text(encoding="utf8")
    (command,) = [
        line
        for line in body.splitlines()
        if line.startswith("python -m scripts.run_bp_ticket_serving ")
    ]
    python, flag, module, *args = shlex.split(command)
    assert (python, flag, module) == ("python", "-m", cli.__name__)
    return args


@pytest.mark.parametrize("live", [True, False], ids=["arrived-before-wake", "after-update"])
def test_documented_context_commands_dispatch_without_opening_an_example(
    tmp_path, monkeypatch, live
):
    # A fresh cwd and fake source contexts keep both paths away from actual records.
    guide = "arrived-candidate-shift.md" if live else "context-shift-serving.md"
    args = documented_args(guide)
    monkeypatch.chdir(tmp_path)
    fake_source = tmp_path / "unused.json"
    lookup = Mock(return_value=nullcontext(fake_source))
    monkeypatch.setattr(context_head_example, "example_context_source", lookup)
    arrived = Mock(return_value={"complete": True})
    synchronous = Mock(return_value={"complete": True})
    monkeypatch.setattr(context_head_live, "run_case", arrived)
    monkeypatch.setattr(context_head_serving, "run_case", synchronous)

    assert cli.main(args) == 0
    if live:
        lookup.assert_not_called()
        synchronous.assert_not_called()
        arrived.assert_called_once_with(Path(SOURCE), reference_mode="drift", arrived_shift=True)
        assert context_head_live.HEAD_SOURCE_SHA == context_head_example.SOURCE_SHA
    else:
        lookup.assert_called_once_with()
        arrived.assert_not_called()
        synchronous.assert_called_once_with(fake_source, shift_diagnostics=True)


def test_distribution_notice_identifies_the_contextual_source_and_its_local_terms():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf8"))
    packages = project["tool"]["setuptools"]
    assert packages["package-dir"][PACKAGE] == Path(SOURCE).parent.as_posix()
    assert Path(SOURCE).name in packages["package-data"][PACKAGE]
    assert "README.md" in packages["package-data"][PACKAGE]
    assert "THIRD_PARTY_NOTICES.md" in project["project"]["license-files"]
    notice = (ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf8")
    (paragraph,) = [part for part in notice.split("\n\n") if SOURCE in part]
    assert f"{PACKAGE}/source.json" in paragraph
    assert "MIT" in paragraph and "README.md" in paragraph
