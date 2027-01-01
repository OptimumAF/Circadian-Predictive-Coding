"""Check tracked page names and the README's inspector recipes, entirely offline."""

from pathlib import Path
import posixpath
import re
import subprocess
from urllib.parse import unquote, urlsplit

import pytest

ROOT = Path(__file__).resolve().parents[1]
GUIDE = "docs/key-door-inspector.md"
COST_REPORT = "docs/reports/neutral-endpoint-profile-20261018.md"
# Check inline Markdown destinations and named references, including wrapped labels.
DESTINATION = re.compile(r"\]\(\s*(<[^>\n]+>|[^\s)]+)|^\[[^]\n]+\]:\s*(<[^>\n]+>|[^\s]+)", re.M)


def _local_html(document: str, body: str) -> set[str]:
    paths = set()
    for inline, reference in DESTINATION.findall(body):
        target = urlsplit((inline or reference).strip("<>"))
        page = unquote(target.path)
        if target.scheme or target.netloc or not page.lower().endswith((".html", ".htm")):
            continue
        paths.add(posixpath.normpath(posixpath.join(posixpath.dirname(document), page)))
    return paths


def _git_paths() -> set[str]:
    """Compare names with the index, including on case-insensitive developer machines."""
    data = subprocess.check_output(
        [
            "git",
            "--no-optional-locks",
            "-c",
            "core.fsmonitor=false",
            "ls-files",
            "-z",
            "--",
            ":(icase)*.html",
            ":(icase)*.htm",
            GUIDE,
            COST_REPORT,
        ],
        cwd=ROOT,
        timeout=10,
    )
    return {path.decode("utf-8") for path in data.split(b"\0") if path}


@pytest.mark.parametrize("document", ["README.md", GUIDE])
def test_local_html_pages_are_tracked(document: str) -> None:
    pages = _local_html(document, (ROOT / document).read_text(encoding="utf-8"))
    missing = sorted(pages - _git_paths())
    assert not missing, (document, missing)


def test_public_inspector_recipes_have_working_readme_anchors() -> None:
    tracked = _git_paths()
    assert {GUIDE, COST_REPORT, "docs/index.html"} <= tracked
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert f"]({COST_REPORT})" in readme
    assert "docs/index.html" in _local_html("README.md", readme)
    sections = (ROOT / GUIDE).read_text(encoding="utf-8").split("\n## ")
    recipes = {
        section.partition("\n")[0].lower().replace(" ", "-"): section for section in sections[1:]
    }
    for anchor in (
        "saved-fifo36-fresh-task-probe",
        "h32-fresh-task-learning-and-old-task-return",
        "public-history-and-bounded-memory-reports",
        "coherent-stream-comparison",
        "recorded-minigrid-fixed-a-run",
    ):
        assert f"]({GUIDE}#{anchor})" in readme
        assert "scripts.build_key_door_inspector --source-artifact " in recipes[anchor]
        assert "--output " in recipes[anchor]


@pytest.mark.parametrize(
    "link",
    [
        "[page](artifacts/runs/historical/inspector.html)",
        "[two\nlines](artifacts/runs/historical/inspector.html?local=1#results)",
        "[file](<artifacts/runs/historical/inspector.html> `title`)",
        "[page][saved]\n[saved]: artifacts/runs/historical/inspector%2Ehtml",
    ],
)
def test_run_pages_are_checked_even_with_fragments_and_reference_syntax(link: str) -> None:
    assert _local_html("README.md", link) == {"artifacts/runs/historical/inspector.html"}


def test_normalize_relative_directories_and_preserve_spelling() -> None:
    local = "[a](../docs/index.html#charts) [b](./Guide.HTML) [c](<#overview>)"
    external = "[x](https://elsewhere.invalid/view.html) [y](//elsewhere.invalid/other.html)"
    assert _local_html(GUIDE, local + external) == {"docs/index.html", "docs/Guide.HTML"}
