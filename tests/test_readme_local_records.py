"""Keep README and inspector citations to ignored run records readable outside the local checkout."""

from pathlib import Path
import re
import unittest

# Restrict this check to inline Markdown destinations. No run files are read.
LOCAL_RECORD = re.compile(
    r"\]\(\s*<?(?:\.\.?/)?artifacts/runs/[^\s)>]+\.md(?=[#?>\s)])",
    re.IGNORECASE,
)


class ReadmeLocalRecords(unittest.TestCase):
    def test_guides_do_not_link_to_local_markdown_records(self) -> None:
        root = Path(__file__).resolve().parents[1]
        for page in ("README.md", "docs/key-door-inspector.md"):
            self.assertEqual(
                LOCAL_RECORD.findall((root / page).read_text(encoding="utf-8")), [], page
            )

    def test_only_local_markdown_destinations_are_flagged(self) -> None:
        for link in (
            "[inspector](../artifacts/runs/example/RESULTS.md)",
            "[original](artifacts/runs/example/RESULTS.md)",
            "[two\nlines](./artifacts/runs/example/results.md#limits)",
            "[record](<artifacts/runs/example/RESULTS.MD>)",
        ):
            self.assertRegex(link, LOCAL_RECORD)
        for text in (
            "Original (local `artifacts/runs/example/RESULTS.md`)",
            "[summary](docs/reports/example.md)",
            "[other](https://example.org/artifacts/runs/example/report.md)",
        ):
            self.assertNotRegex(text, LOCAL_RECORD)
