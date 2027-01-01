"""Compare the printed inventory to the dated register and public guide declarations."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
import re

from derived_report_reference import evidence

from scripts.derived_report_tables import render_index
from src.app.historical_derived_reports import project

_DOCS = Path(__file__).resolve().parents[1] / "docs"
_PREFIX = "artifacts/runs/"
_PAIR = re.compile(
    r"^### (derived-[a-z-]+)\n\n"
    r"- `([^`\n]+)`\n- `([^`\n]+)`\n"
    r"- ([\d,]+) bytes each\. `([0-9a-f]{64})`$",
    re.MULTILINE,
)


def _pairs() -> dict[str, tuple[str, str, int, str]]:
    guide = (_DOCS / "derived-report-pairs.md").read_text(encoding="utf-8")
    matches = _PAIR.findall(guide)
    result = {
        family: (_PREFIX + first, _PREFIX + repeat, int(size.replace(",", "")), digest)
        for family, first, repeat, size, digest in matches
    }
    assert len(matches) == len(result) == 11
    return result


def _exceptions() -> dict[str, str]:
    guide = (_DOCS / "derived-report-exceptions.md").read_text(encoding="utf-8")
    section = guide.split("## Publication lookup\n")[1].split("\n## ", 1)[0]
    entries = re.findall(r"^\| `([^`\n]+)` \| (failed|timeout) \|$", section, re.MULTILINE)
    assert len(entries) == len(dict(entries)) == 27
    return dict(entries)


def _positions(field: str) -> list[int]:
    return [int(value) for value in field.split(", ")]


def test_public_index_resolves_all_addresses_and_preserves_attempt_status():
    plan, _ = evidence()
    paths = list(plan)
    assert len(paths) == 190
    assert sum(pin[0] for pin in plan.values()) == 696_611_006
    pairs = _pairs()
    # Register paths are sorted, while the guide groups reports by project phase.
    families = list(dict.fromkeys(pin[2] for pin in plan.values()))
    assert set(pairs) == set(families)
    exceptions = _exceptions()
    assert list(exceptions) == [path for path in paths if path in exceptions]

    primary = {}
    for family, (first, repeat, size, digest) in pairs.items():
        for name, status in ((first, "accepted"), (repeat, "repeat")):
            assert plan[name][:3] == (size, digest, family)
            assert name not in exceptions and name not in primary
            primary[name] = status
    statuses = [primary.get(path, exceptions.get(path, "support")) for path in paths]
    assert Counter(statuses) == {
        "accepted": 11,
        "repeat": 11,
        "support": 141,
        "failed": 22,
        "timeout": 5,
    }
    for suffix in ("", "-repeat"):
        pure = f"{_PREFIX}p610-outcome-cost-pure{suffix}/outcome-costs.result.json"
        assert statuses[paths.index(pure)] == "support"
        assert plan[pure][:2] == (
            39_777_631,
            "73f5892ef7d152a9a1ada89d59f877483e720026ca160a7afb146c53f4a7f4e8",
        )

    rows = project(plan.copy())
    assert [row["path"] for row in rows] == paths
    assert [row["publication"] for row in rows] == statuses
    assert [row["primary"] for row in rows] == [path in primary for path in paths]
    text = render_index(rows)
    raw = text.encode("utf-8")
    assert len(raw) == 3712
    assert sha256(raw).hexdigest() == (
        "cf5c435a9cea2f6fd71d938e9f249fe284b49006ce6682f8c50b7d0d47b3e5b7"
    )

    # Parse both tables independently. A digest group may cross family boundaries.
    tables = [
        line[2:-2].split(" | ") for line in text.splitlines() if line.startswith("| `derived-")
    ]
    assert len(tables) == 22
    identities = [pin[:2] for pin in plan.values()]
    multiplicity = Counter(identities)
    for family, inventory, published in zip(families, tables[:11], tables[11:], strict=True):
        label, count, results, others, shared, failed, timeout = inventory
        assert label == f"`{family}`"
        group = [i for i, path in enumerate(paths) if plan[path][2] == family]
        assert int(count) == len(group)
        assert _positions(results) == [i for i in group if paths[i] in primary]
        assert _positions(others) == [i for i in group if paths[i] not in primary]
        assert int(shared) == sum(multiplicity[identities[i]] > 1 for i in group)
        assert int(failed) == sum(statuses[i] == "failed" for i in group)
        assert int(timeout) == sum(statuses[i] == "timeout" for i in group)

        first, repeat, size, digest = pairs[family]
        assert published == [
            label,
            str(paths.index(first)),
            str(paths.index(repeat)),
            str(size),
            f"`{digest}`",
        ]
