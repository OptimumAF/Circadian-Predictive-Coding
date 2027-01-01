"""Cross-check tracked publication claims only. No run paths are opened or admitted."""

import ast
from hashlib import sha256
import json
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
INPUTS = "src/config/p612_findings_inputs.json"
PUBLICATION = "src/config/p612_findings_publication.json"
GUIDE = "docs/p610-outcome-cost-presentation.md"
FIGURES = "docs/historical-outcome-figures.md"
AUDIT = "docs/p610-original-acceptance-audit.md"
EXPORTER = "scripts/export_historical_outcome_figures.py"
PURE = "artifacts/runs/p610-outcome-cost-pure"
PURE_DIGEST = "73f5892ef7d152a9a1ada89d59f877483e720026ca160a7afb146c53f4a7f4e8"
PURE_SIZE = 39_777_631
FIRST = "artifacts/runs/p610-outcome-costs"
REPAIRED = FIRST + "-v2"
HANDOFF = REPAIRED + "-handoff-validation.json"
FILES = {
    "result": "outcome-costs.result.json",
    "markdown": "outcome-costs.md",
    "request": "outcome-costs.request.json",
    "audit": "outcome-costs.audit.json",
}
Metadata = dict[str, Any]


def _text(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def _identity(size: int, digest: str) -> Metadata:
    return {"byte_count": size, "sha256": digest}


def _pure_projection(source: str, figures: str, guide: str) -> None:
    # Read declarations only. Never import the exporter or its IO dependencies.
    expected = {
        "SOURCE": f"Path('{PURE}/{FILES['result']}')",
        "SOURCE_SHA256": repr(PURE_DIGEST),
        "SOURCE_BYTES": str(PURE_SIZE),
        "NOTICE": "'HISTORICAL ARTIFACT RENDERING - no new experiment or protocol reproduction'",
    }
    module = ast.parse(source)
    for name, value in expected.items():
        declarations = [
            ast.unparse(statement.value)
            for statement in module.body
            if isinstance(statement, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == name for target in statement.targets
            )
        ]
        assert declarations == [value], name
    digest, size = PURE_DIGEST, PURE_SIZE
    assert f"**{size:,} complete bytes** to SHA256 `{digest}`" in figures
    assert f"`{PURE}{{,-repeat}}` outputs repeat exactly:" in guide
    assert f"| {FILES['result']} | {size:,} | {digest} |" in guide
    assert (
        "| outcome-costs.md | 218,959 | 4df6122951de6982976a74fa10ba7589fc6b967225fe4e413032cdde4dff1d9d |"
        in guide
    )
    assert "**zero fresh official report-reader calls**" in guide
    assert (
        "Removing only new provenance reproduces the entire accepted original pure "
        f"body at **{digest[:8]}...{digest[-4:]} / {size:,} bytes**."
    ) in guide


def _timeout(inputs: Metadata, guide: str, audit: str) -> None:
    names = {*FILES.values(), "outcome-costs.claim"}
    assert inputs["failure_groups"]["p610_timeout"] == {
        "partial_parts": {name: f"{FIRST}/{name}" for name in names},
        "preservation": FIRST + "-timeout-preservation.json",
        "repaired_validation": REPAIRED + "-validation.json",
        "timeout": FIRST + "-validation-timeout.json",
    }
    records = inputs["records"]
    assert {path for path in records if path.startswith(FIRST + "/")} == {
        f"{FIRST}/{name}" for name in names
    }
    assert sum(path.startswith(FIRST + "-attempt-v1-source/") for path in records) == 11
    assert FIRST + "-validation-timeout.json" in records
    assert "The first actual derivative timed out at its unchanged 240-second cap" in audit
    assert "Its remaining claim invalidates the nominal completed audit." in audit
    assert "no child terminal call counts are invented for the killed run." in audit
    assert (
        "No successful publication/readback or child terminal reader/guard count is "
        "claimed for that killed process. A completed audit alone is insufficient."
    ) in guide


def _bundles(inputs: Metadata, publication: Metadata, guide: str) -> None:
    body = inputs["bodies"]["outcome_costs"]
    result = _identity(
        39_956_601, "5ba4d44772838113a244807b2033e8e24ef3a77ec8fe74bb967b795f7f1d4bfd"
    )
    markdown = _identity(
        397_929, "9173df3cd6d0921baf699c890d03f88ca61ad46c44ebe6aa0468b7a3b51b4d12"
    )
    assert body == {
        "path": f"{REPAIRED}/{FILES['result']}",
        "repeat_path": f"{REPAIRED}-repeat/{FILES['result']}",
        "identity": result,
    }
    assert f"`{Path(REPAIRED).name}{{,-repeat}}` directories" in guide
    for role, label, identity in (
        ("result", "results", result),
        ("markdown", "Markdown views", markdown),
    ):
        assert (
            f"Both complete {label}: **{identity['byte_count']:,} bytes**, SHA `{identity['sha256']}`."
            in guide
        )
        # Failed and successful views have identical lengths, with different digests.
        failed = inputs["records"][f"{FIRST}/{FILES[role]}"]
        assert failed["byte_count"] == identity["byte_count"]
        assert failed["sha256"] != identity["sha256"]

    # P6.12 separately pins the request and audit for each publication.
    bundles = [b for b in publication["current_bundles"] if b["kind"] == "outcome_costs"]
    assert sorted(b["directory"] for b in bundles) == [REPAIRED, REPAIRED + "-repeat"]
    for bundle in bundles:
        directory = bundle["directory"]
        identities = {"result": result, "markdown": markdown}
        if directory == REPAIRED:
            identities["request"] = _identity(
                173475, "c883f343e33287048ead17eaa85890dc01af79e8c45cc91f3051b0a1e01d148c"
            )
            identities["audit"] = _identity(
                159854, "0045c66aefa7414364ce076c7479419a7c3e825905fe93590dfb2cfb5ded610c"
            )
        else:
            identities["request"] = _identity(
                173482, "5d5bcb3b081928f8f2721b52e4dde665e58b765c273bf16dd7ebf82a6484bf38"
            )
            identities["audit"] = _identity(
                159853, "4d9de8791aaf0f867de38d504b972ea0b4c7dd8e88b6a3420a29068dfb23eb5e"
            )
        assert bundle["prefix"] == "outcome-costs"
        assert bundle["parts"] == {
            role: {"path": f"{directory}/{name}", "identity": identities[role]}
            for role, name in FILES.items()
        }

    assert inputs["historical_handoffs"].count(HANDOFF) == 1
    assert publication["upstream_handoffs"]["outcome_costs"] == {
        "identity": inputs["records"][HANDOFF],
        "path": HANDOFF,
    }


def _receipts(inputs: Metadata, guide: str, audit: str) -> None:
    # A digest appearing elsewhere on the page does not identify the named receipt.
    validation = REPAIRED + "-validation.json"
    acceptance = "artifacts/runs/p610-original-acceptance-audit.json"
    for path, citation in (
        (HANDOFF, f"`{Path(HANDOFF).name}` is"),
        (validation, f"`{Path(validation).name}` is"),
        (acceptance, f"`{Path(acceptance).name}` is"),
        (FIRST + "-timeout-preservation.json", "`p610-outcome-costs-timeout-preservation.json`,"),
        (FIRST + "-source.json", f"`{FIRST}-source.json` is"),
        (FIRST + "-correctness-validation.json", f"`{FIRST}-correctness-validation.json` is"),
        (REPAIRED + "-source.json", "`p610-outcome-costs-v2-source.json`,"),
        (
            REPAIRED + "-correctness-validation.json",
            "`p610-outcome-costs-v2-correctness-validation.json` is",
        ),
    ):
        receipt = inputs["records"][path]
        pin = f"**{receipt['byte_count']:,} bytes**, SHA `{receipt['sha256']}`"
        assert f"{citation} {pin}" in guide
        if path in (acceptance, validation):
            assert f"`{path}` is {pin}" in audit


def _claims(guide: str, figures: str, audit: str) -> None:
    assert (
        "Both independent readbacks preserve every request/result/Markdown/audit byte"
        in guide.replace("/ ", "/")
    )
    assert "each below 240 seconds." in guide
    assert "each below the original inner 180-second gate." in guide
    assert "**4 report / 16 original training / 8 scored**" in guide
    assert "under the unchanged 120-second pure envelope; no additional reader." in guide
    assert "with zero new original readers and all 24 scientific guards zero" in audit
    assert (
        "Both actual fixed CLI publications and both independent whole original-reader reconstructions exit 0"
        in audit
    )
    assert (
        "Every operation runs one unchanged whole report reader, four unchanged complete training readers and two unchanged scored readers: **4 / 16 / 8 total**."
        in audit
    )
    assert "All 24 guards zero, zero new reader/scientific calls." in guide
    assert (
        "Per-arm isolated durations/RSS and continuous history stay explicitly unmeasured." in guide
    )
    for claim in (
        "Arm and secondary paired lines use the existing marginal 95% Student-t intervals.",
        "Primary paired lines use the existing Bonferroni 116-statement model-based intervals, with the original left-minus-right sign.",
        "Negative values, above-one retention, both null reasons and `[observed/planned]` counts remain.",
        "Stages are not additive live RAM; shared FIFO bytes are not allocated to arms.",
        "Per-arm wall time, RSS, guard duration and continuous history remain unmeasured.",
        "Repeats add no independent replications or new original work.",
        "These figures do not claim reproduction under the new protocol.",
    ):
        assert claim in figures


def _prose(path: str) -> str:
    return " ".join(_text(path).split())


def test_historical_projection_and_companion_roles() -> None:
    # Compare LF Git text even on a CRLF checkout. This pins the catalog's
    # own published identity, including the snapshot and occupied-attempt pins.
    raw = _text(INPUTS).encode()
    catalog_pin = _identity(
        23_515, "55ed0854de4235a6f3daffe8f69b59ccf38a4db796a9baa62861a40424581d6e"
    )
    assert _identity(len(raw), sha256(raw).hexdigest()) == catalog_pin
    inputs = json.loads(raw)
    publication = json.loads(_text(PUBLICATION))
    assert publication["synthesis_catalog"] == {
        "path": INPUTS,
        "identity": catalog_pin,
    }
    guide, figures, audit = map(_prose, (GUIDE, FIGURES, AUDIT))
    _pure_projection(_text(EXPORTER), figures, guide)
    _timeout(inputs, guide, audit)
    _bundles(inputs, publication, guide)
    _receipts(inputs, guide, audit)
    _claims(guide, figures, audit)


@pytest.mark.parametrize("replacement", [FIRST, REPAIRED, REPAIRED + "-repeat", PURE + "-repeat"])
def test_exporter_cannot_switch_to_a_companion(replacement: str) -> None:
    with pytest.raises(AssertionError, match="SOURCE"):
        _pure_projection(_text(EXPORTER).replace(PURE, replacement), _prose(FIGURES), _prose(GUIDE))


@pytest.mark.parametrize("part", [*FILES.values(), "outcome-costs.claim"])
def test_timeout_requires_every_occupied_part(part: str) -> None:
    inputs = json.loads(_text(INPUTS))
    del inputs["records"][f"{FIRST}/{part}"]
    with pytest.raises(AssertionError):
        _timeout(inputs, _prose(GUIDE), _prose(AUDIT))


@pytest.mark.parametrize("role", list(FILES))
def test_timeout_part_cannot_become_a_published_part(role: str) -> None:
    inputs = json.loads(_text(INPUTS))
    publication = json.loads(_text(PUBLICATION))
    failed = inputs["records"][f"{FIRST}/{FILES[role]}"]
    for bundle in publication["current_bundles"]:
        if bundle["kind"] == "outcome_costs":
            bundle["parts"][role]["identity"] = failed
    if role == "result":
        inputs["bodies"]["outcome_costs"]["identity"] = failed
    with pytest.raises(AssertionError):
        _bundles(inputs, publication, _prose(GUIDE))


@pytest.mark.parametrize("role", list(FILES))
def test_repeat_cannot_borrow_primary_part(role: str) -> None:
    publication = json.loads(_text(PUBLICATION))
    primary, repeat = sorted(
        (b for b in publication["current_bundles"] if b["kind"] == "outcome_costs"),
        key=lambda b: b["directory"],
    )
    if role in ("request", "audit"):
        repeat["parts"][role]["identity"] = primary["parts"][role]["identity"]
    else:
        repeat["parts"][role]["path"] = primary["parts"][role]["path"]
    with pytest.raises(AssertionError):
        _bundles(json.loads(_text(INPUTS)), publication, _prose(GUIDE))


@pytest.mark.parametrize(
    ("document", "old", "new"),
    [
        (GUIDE, "zero fresh official", "four fresh official"),
        (GUIDE, "No successful publication/readback", "One successful publication/readback"),
        (GUIDE, "16 original training", "20 original training"),
        (GUIDE, "independent readbacks preserve", "independent readbacks omit"),
        (GUIDE, "each below 240 seconds.", "each below 300 seconds."),
        (GUIDE, "no additional reader.", "one additional reader."),
        (AUDIT, "zero new original readers", "four new original readers"),
        (AUDIT, "4 / 16 / 8 total", "5 / 20 / 10 total"),
        (AUDIT, "remaining claim invalidates", "remaining claim validates"),
        (FIGURES, "marginal 95%", "simultaneous 95%"),
        (FIGURES, "left-minus-right", "right-minus-left"),
        (FIGURES, "both null reasons", "one null reason"),
        (FIGURES, "Negative values,", "Nonnegative values,"),
        (FIGURES, "not allocated to arms", "allocated to arms"),
        (FIGURES, "remain unmeasured", "were measured"),
        (FIGURES, "no independent replications", "two independent replications"),
        (FIGURES, "do not claim reproduction", "claim reproduction"),
    ],
)
def test_modified_historical_authority_is_refused(document: str, old: str, new: str) -> None:
    texts = {path: _prose(path) for path in (GUIDE, FIGURES, AUDIT)}
    assert old in texts[document]
    texts[document] = texts[document].replace(old, new)
    guide, figures, audit = texts[GUIDE], texts[FIGURES], texts[AUDIT]
    with pytest.raises(AssertionError):
        _pure_projection(_text(EXPORTER), figures, guide)
        _timeout(json.loads(_text(INPUTS)), guide, audit)
        _claims(guide, figures, audit)


@pytest.mark.parametrize(
    "path", [FIRST + "-timeout-preservation.json", REPAIRED + "-validation.json", HANDOFF]
)
def test_receipt_cannot_borrow_another_hash(path: str) -> None:
    inputs = json.loads(_text(INPUTS))
    inputs["records"][path]["sha256"] = inputs["records"][FIRST + "-source.json"]["sha256"]
    with pytest.raises(AssertionError):
        _receipts(inputs, _prose(GUIDE), _prose(AUDIT))


def test_companion_handoff_must_bind_both_catalogs() -> None:
    inputs = json.loads(_text(INPUTS))
    publication = json.loads(_text(PUBLICATION))
    publication["upstream_handoffs"]["outcome_costs"]["identity"] = inputs["records"][
        REPAIRED + "-validation.json"
    ]
    with pytest.raises(AssertionError):
        _bundles(inputs, publication, _prose(GUIDE))


def test_pure_body_pin_cannot_move_to_repaired_digest() -> None:
    source = _text(EXPORTER)
    publication_pin = json.loads(_text(INPUTS))["bodies"]["outcome_costs"]["identity"]
    swapped = source.replace(PURE_DIGEST, publication_pin["sha256"])
    with pytest.raises(AssertionError, match="SOURCE_SHA256"):
        _pure_projection(swapped, _prose(FIGURES), _prose(GUIDE))
