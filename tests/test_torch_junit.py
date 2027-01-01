"""Exercise the manual CPU report gate with literal XML only."""

from pathlib import Path
import re
import xml.etree.ElementTree as ET

import pytest

from tools.check_torch_junit import check_coverage, check_report, required_reports


SELECTION = {
    "TORCH_CPU_TESTS": "tests/test_core.py tests/test_core_extra.py",
    "TORCH_REFERENCES": "tests/test_reference.py",
    "TORCH_TICKETS": "tests/test_ticket.py",
    "RECURRENT_TESTS": "tests/test_first.py tests/test_second.py",
}


# Keep the reviewed modules independent of the workflow. Pytest and the guard
# could otherwise agree after replacing a file or exchanging files across groups.
_REVIEWED = {
    "TORCH_CPU_TESTS": (
        "tests/test_resnet50_variants.py",
        "tests/test_resnet50_benchmark.py",
        "tests/test_matched_head_benchmark.py",
        "tests/test_matched_head_capacity.py",
        "tests/test_isolated_head_memory.py",
        "tests/test_matched_head_tuning.py",
        "tests/test_repeated_head_confirmation.py",
        "tests/test_process_memory.py",
        "tests/test_phase6_isolated_memory_cli_smoke.py",
        "tests/test_phase6_multiseed_cli_smoke.py",
        "tests/test_cifar_representative_confirmation.py",
        "tests/test_cifar_representative_feasibility.py",
        "tests/test_cifar_representative_restore.py",
        "tests/test_cifar_representative_selection.py",
        "tests/test_cifar_representative_study.py",
    ),
    "TORCH_REFERENCES": (
        "tests/test_clm_head_learner.py",
        "tests/test_clm_live_memory_fallback.py",
        "tests/test_linear_pc_reference.py",
        "tests/test_linear_pc_scaling.py",
        "tests/test_matched_backprop.py",
        "tests/test_residual_linear_pc.py",
        "tests/test_attribution_stream_continuation.py",
        "tests/test_categorical_pc_weighted.py",
    ),
    "TORCH_TICKETS": ("tests/test_ticket_ce_tasks.py",),
    "RECURRENT_TESTS": (
        "tests/test_minigrid_junction_gate.py",
        "tests/test_minigrid_junction_protocol.py",
        "tests/test_minigrid_two_decoy_layouts.py",
        "tests/test_minigrid_two_decoy_transfer.py",
        "tests/test_minigrid_on_policy.py",
        "tests/test_minigrid_on_policy_runner.py",
    ),
}


def _require_reviewed_roster(declared: dict[str, str]) -> None:
    for key, reviewed in _REVIEWED.items():
        selected = tuple(declared.get(key, "").split())
        if selected != reviewed:
            raise ValueError(f"{key}: expected ordered modules {reviewed}, found {selected}")


def _write(path: Path, *classes: str) -> None:
    root = ET.Element("testsuites")
    suite = ET.SubElement(
        root, "testsuite", tests=str(len(classes)), skipped="0", failures="0", errors="0"
    )
    for classname in classes:
        ET.SubElement(suite, "testcase", classname=classname, name="test_check[1.2::x/y]")
    ET.ElementTree(root).write(path)


def test_ci_binds_the_same_files_to_pytest_and_the_guard(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    workflow = (root / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    job = workflow.split("\n  torch-cpu:\n", 1)[1].split("\n  windows-native:", 1)[0]
    declared = {}
    for key, size in zip(SELECTION, (15, 8, 1, 6), strict=True):
        lines = re.findall(rf"^ +{key}: (.+)$", workflow, re.MULTILINE)
        assert len(lines) == 1
        value = lines[0]
        if value == ">-":
            block = workflow.split(f"{key}: >-\n", 1)[1]
            selection = re.match(r"(?: +tests/[^\n]+\n)+", block)
            assert selection is not None
            value = selection.group()
        assert len(value.split()) == size
        assert all((root / file).is_file() for file in value.split())
        declared[key] = value

    _require_reviewed_roster(declared)
    assert "--junitxml=torch-cpu.xml $TORCH_CPU_TESTS" in job
    assert "--junitxml=torch-references.xml $TORCH_REFERENCES" in job
    assert '--junitxml=torch-tickets.xml "$TORCH_TICKETS"' in job
    assert "for file in $RECURRENT_TESTS; do" in job
    assert '--junitxml="$(basename "$file" .py).xml" "$file"' in job
    assert "run: python tools/check_torch_junit.py" in job
    reports = required_reports(declared)
    assert len(reports) == 9
    for filename, files in reports.items():
        _write(tmp_path / filename, *(f"tests.{Path(file).stem}" for file in files))
    check_coverage(tmp_path, declared)


@pytest.mark.parametrize(
    ("group", "change"),
    [
        ("TORCH_CPU_TESTS", "substitute"),
        ("TORCH_REFERENCES", "omit"),
        ("TORCH_TICKETS", "swap_groups"),
        ("RECURRENT_TESTS", "reorder"),
    ],
)
def test_refuse_roster_drift_even_when_the_selected_modules_can_all_report(
    group: str, change: str
) -> None:
    files = {key: list(paths) for key, paths in _REVIEWED.items()}
    if change == "substitute":
        # A real but unrelated module can pass the old count and existence checks.
        files[group][-1] = "tests/test_torch_junit.py"
    elif change == "omit":
        files[group].pop()
    elif change == "swap_groups":
        recurrent = files["RECURRENT_TESTS"]
        files[group][0], recurrent[0] = recurrent[0], files[group][0]
    elif change == "reorder":
        files[group].reverse()
    else:
        pytest.fail(f"unknown mutation {change}")

    declared = {key: " ".join(paths) for key, paths in files.items()}
    assert len(required_reports(declared)) == 9
    with pytest.raises(ValueError, match=group):
        _require_reviewed_roster(declared)


def test_allow_nested_classes_parameters_and_repeated_subtest_names(tmp_path: Path) -> None:
    _write(
        tmp_path / "torch-cpu.xml",
        "tests.test_core",
        "tests.test_core_extra.Outer.TestClass",
        "tests.test_core_extra.Outer.TestClass",
    )
    _write(tmp_path / "torch-references.xml", "tests.test_reference")
    _write(tmp_path / "torch-tickets.xml", "tests.test_ticket")
    _write(tmp_path / "test_first.xml", "tests.test_first")
    _write(tmp_path / "test_second.xml", "tests.test_second")
    check_coverage(tmp_path, SELECTION)
    # Swapping two reports preserves the global union of passing modules.
    _write(tmp_path / "torch-tickets.xml", "tests.test_reference")
    _write(tmp_path / "torch-references.xml", "tests.test_ticket")
    with pytest.raises(ValueError, match=r"torch-references\.xml.*test_reference.*test_ticket"):
        check_coverage(tmp_path, SELECTION)


def test_nonempty_group_cannot_hide_a_missing_file_with_a_common_prefix(tmp_path: Path) -> None:
    path = tmp_path / "torch-cpu.xml"
    _write(path, "tests.test_core_extra", "tests.test_core_extra.Other")
    with pytest.raises(ValueError, match=r"missing modules .*tests/test_core\.py"):
        check_coverage(tmp_path, SELECTION)


def test_passing_subtests_may_increase_the_counter_but_never_supply_missing_modules(
    tmp_path: Path,
) -> None:
    path = tmp_path / "torch-cpu.xml"
    path.write_text(
        '<testsuites><testsuite tests="5" skipped="0" failures="0" errors="0">'
        '<testcase classname="tests.test_core.TestExample" name="test_pair" />'
        '<testcase classname="tests.test_core" name="test_named[nested.case]" />'
        '<testcase classname="tests.test_core" name="test_named[alt::shape]" />'
        "</testsuite></testsuites>",
        encoding="utf-8",
    )
    check_report(path, {"tests/test_core.py"})
    with pytest.raises(ValueError, match="test_core_extra"):
        check_coverage(tmp_path, SELECTION)


@pytest.mark.parametrize(
    "key,value",
    [
        ("TORCH_CPU_TESTS", " "),
        ("TORCH_REFERENCES", "tests/test_core.py"),
        ("TORCH_TICKETS", "tests/test_a.py tests/test_b.py"),
        ("RECURRENT_TESTS", ""),
        ("RECURRENT_TESTS", "tests/test_first.py tests/test_first.py"),
        ("RECURRENT_TESTS", "tests/test_other.py::test_any"),
        ("RECURRENT_TESTS", "other/test_other.py"),
        ("RECURRENT_TESTS", "tests/sub/test_nested.py"),
        ("RECURRENT_TESTS", "tests/../test_escape.py"),
    ],
)
def test_refuse_bad_selections_before_opening_xml(key: str, value: str) -> None:
    with pytest.raises(ValueError, match=key):
        required_reports({**SELECTION, key: value})


@pytest.mark.parametrize(
    "attribute,value",
    [
        ("tests", "0"),
        ("tests", "NaN"),
        ("tests", None),
        ("skipped", "1"),
        ("errors", "1"),
        ("failures", "1"),
        ("skipped", None),
        ("failures", None),
        ("errors", None),
    ],
)
def test_refuse_incomplete_or_adverse_counts(
    tmp_path: Path, attribute: str, value: str | None
) -> None:
    path = tmp_path / "torch-tickets.xml"
    _write(path, "tests.test_ticket")
    doc = ET.parse(path)
    suite = doc.getroot()[0]
    if value is None:
        suite.attrib.pop(attribute)
    else:
        suite.set(attribute, value)
    doc.write(path)
    with pytest.raises(ValueError, match="torch-tickets.xml"):
        check_report(path, {"tests/test_ticket.py"})


@pytest.mark.parametrize("outcome", ["skipped", "failure", "error"])
def test_zero_counter_cannot_hide_a_bad_case(tmp_path: Path, outcome: str) -> None:
    path = tmp_path / "torch-tickets.xml"
    _write(path, "tests.test_ticket")
    doc = ET.parse(path)
    ET.SubElement(doc.getroot()[0][0], outcome)
    doc.write(path)
    with pytest.raises(ValueError, match="torch-tickets.xml"):
        check_report(path, {"tests/test_ticket.py"})


@pytest.mark.parametrize(
    "classname", ["", "tests.test_ticket.", "other.test_ticket", "tests.test_ticket_extra"]
)
def test_refuse_unknown_or_ambiguous_case_module(tmp_path: Path, classname: str) -> None:
    path = tmp_path / "torch-tickets.xml"
    _write(path, classname)
    with pytest.raises(ValueError, match="torch-tickets.xml"):
        check_report(path, {"tests/test_ticket.py"})


def test_missing_corrupt_and_empty_reports_fail(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="torch-cpu.xml"):
        check_coverage(tmp_path, SELECTION)
    path = tmp_path / "torch-cpu.xml"
    path.write_text("<incomplete", encoding="utf-8")
    with pytest.raises(ET.ParseError):
        check_coverage(tmp_path, SELECTION)
    path.write_text("<testsuites/>", encoding="utf-8")
    with pytest.raises(ValueError, match="one pytest suite"):
        check_coverage(tmp_path, SELECTION)
    _write(path)
    with pytest.raises(ValueError, match="empty"):
        check_coverage(tmp_path, SELECTION)


def test_refuse_undercount_hidden_suite_and_missing_case_name(tmp_path: Path) -> None:
    path = tmp_path / "torch-cpu.xml"
    _write(path, "tests.test_core", "tests.test_core_extra")
    report = ET.parse(path)
    suite = report.getroot()[0]
    suite.set("tests", "1")
    report.write(path)
    with pytest.raises(ValueError, match="case count"):
        check_coverage(tmp_path, SELECTION)
    suite.set("tests", "2")
    extra = ET.SubElement(suite, "testsuite")
    report.write(path)
    with pytest.raises(ValueError, match="nested"):
        check_coverage(tmp_path, SELECTION)
    suite.remove(extra)
    suite[0].attrib.pop("name")
    report.write(path)
    with pytest.raises(ValueError, match="identity"):
        check_coverage(tmp_path, SELECTION)
